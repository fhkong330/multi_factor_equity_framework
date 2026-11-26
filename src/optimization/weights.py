"""Signed SLSQP allocations, independent constraint/first-order diagnostics."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from ..risk.ff3 import validate_covariance,covariance_from_snapshot
from .weight_config import WEIGHT_CONFIG,STRATEGIES


class OptimizationUnavailable(ValueError):pass


def feasible_inputs(mu,covariance,sides,tickers,config=WEIGHT_CONFIG):
    mu=np.asarray(mu,dtype=float);sigma=np.asarray(covariance,dtype=float);sides=np.asarray(sides)
    n=len(tickers)
    if len(set(tickers))!=n or mu.shape!=(n,) or sigma.shape!=(n,n) or sides.shape!=(n,):raise OptimizationUnavailable('Input dimensions/ticker uniqueness disagree.')
    if not np.isfinite(mu).all():raise OptimizationUnavailable('Nonfinite expected return.')
    if not set(sides).issubset({'long','short'}):raise OptimizationUnavailable('Unknown side assignment.')
    long=sides=='long';short=sides=='short'
    if long.sum()!=config.long_candidates or short.sum()!=config.short_candidates:raise OptimizationUnavailable('Candidate counts differ from configured counts.')
    if config.max_absolute_weight<=0 or config.long_exposure<=0 or config.short_exposure>=0 or config.risk_aversion<=0:raise OptimizationUnavailable('Invalid exposure/cap/lambda settings.')
    if config.solver!='SLSQP' or config.max_iterations<1 or config.solver_ftol<=0:raise OptimizationUnavailable('Invalid solver settings.')
    if abs(config.long_exposure+config.short_exposure-config.net_exposure)>config.exposure_tolerance or abs(config.long_exposure-config.short_exposure-config.gross_exposure)>config.exposure_tolerance:
        raise OptimizationUnavailable('Gross/net metadata inconsistent with side budgets.')
    if long.sum()*config.max_absolute_weight+config.exposure_tolerance<config.long_exposure or short.sum()*config.max_absolute_weight+config.exposure_tolerance<-config.short_exposure:
        raise OptimizationUnavailable('Individual caps cannot supply the required side budget.')
    try:diagnostics=validate_covariance(sigma)
    except ValueError as error:raise OptimizationUnavailable(str(error)) from None
    lower=np.where(long,0.,-config.max_absolute_weight);upper=np.where(long,config.max_absolute_weight,0.)
    return mu,sigma,long,short,lower,upper,diagnostics


def constraint_diagnostics(weights,sides,config=WEIGHT_CONFIG):
    w=np.asarray(weights,dtype=float);sides=np.asarray(sides);long=sides=='long';short=sides=='short'
    if w.shape!=sides.shape or not np.isfinite(w).all():return dict(valid=False,reason='nonfinite_or_inconsistent_weights')
    lo=np.where(long,0.,-config.max_absolute_weight);hi=np.where(long,config.max_absolute_weight,0.)
    equality=max(abs(w[long].sum()-config.long_exposure),abs(w[short].sum()-config.short_exposure))
    bounds=max(float(np.max(lo-w)),float(np.max(w-hi)),0.)
    gross=float(np.abs(w).sum());net=float(w.sum())
    valid=equality<=config.exposure_tolerance and bounds<=config.bound_tolerance and abs(gross-config.gross_exposure)<=config.exposure_tolerance and abs(net-config.net_exposure)<=config.exposure_tolerance
    return dict(valid=bool(valid),long_exposure=float(w[long].sum()),short_exposure=float(w[short].sum()),
        gross_exposure=gross,net_exposure=net,maximum_absolute_weight=float(np.abs(w).max()),
        maximum_side_budget_error=float(equality),maximum_bound_violation=bounds,
        nonzero_long=int((np.abs(w[long])>config.nonzero_tolerance).sum()),nonzero_short=int((np.abs(w[short])>config.nonzero_tolerance).sum()),
        weights_at_cap=int(np.isclose(np.abs(w),config.max_absolute_weight,atol=config.active_bound_tolerance,rtol=0).sum()))


def equal_weights(sides,config=WEIGHT_CONFIG):
    sides=np.asarray(sides);long=sides=='long';short=sides=='short'
    if not long.any() or not short.any():raise OptimizationUnavailable('Both sides are required.')
    w=np.where(long,config.long_exposure/long.sum(),config.short_exposure/short.sum())
    if not constraint_diagnostics(w,sides,config)['valid']:raise OptimizationUnavailable('Equal Weight initialization infeasible.')
    return w


def return_oriented_start(mu,sides,tickers,config=WEIGHT_CONFIG):
    sides=np.asarray(sides);w=np.zeros(len(mu));names=np.asarray(tickers)
    for side,budget,sign in [('long',config.long_exposure,1.),('short',-config.short_exposure,-1.)]:
        indices=np.flatnonzero(sides==side)
        order=np.lexsort((names[indices],-mu[indices] if side=='long' else mu[indices]))
        remaining=budget
        for i in indices[order]:
            allocation=min(config.max_absolute_weight,remaining);w[i]=sign*allocation;remaining-=allocation
            if remaining<=1e-14:break
    if not constraint_diagnostics(w,sides,config)['valid']:raise OptimizationUnavailable('Return-oriented initialization infeasible.')
    return w


def objective_and_gradient(w,mu,sigma,method,config=WEIGHT_CONFIG):
    expected=float(w@mu);variance=float(w@sigma@w)
    if not np.isfinite([expected,variance]).all() or variance<0:raise OptimizationUnavailable('Invalid objective return/variance; no covariance repair.')
    variance_gradient=(sigma+sigma.T)@w
    if method=='max_sharpe':
        if variance<=0:raise OptimizationUnavailable('Equity-book return-to-risk requires positive variance.')
        volatility=np.sqrt(variance)
        value=expected/volatility;gradient=mu/volatility-expected*variance_gradient/(2*variance**1.5)
    elif method=='mean_variance':
        value=expected-config.risk_aversion*.5*variance;gradient=mu-config.risk_aversion*.5*variance_gradient
    else:raise ValueError('Objective must be max_sharpe or mean_variance.')
    if not np.isfinite(value) or not np.isfinite(gradient).all():raise OptimizationUnavailable('Nonfinite objective or gradient.')
    return float(value),np.asarray(gradient)


def kkt_diagnostics(weights,minimization_gradient,sides,config=WEIGHT_CONFIG):
    """Box-constrained equality KKT residuals; no projected/altered weights."""
    w=np.asarray(weights);g=np.asarray(minimization_gradient);sides=np.asarray(sides);residuals=[];duals={};complementarity=[]
    for side in ('long','short'):
        mask=sides==side;ww=w[mask];gg=g[mask]
        lower=0. if side=='long' else -config.max_absolute_weight;upper=config.max_absolute_weight if side=='long' else 0.
        at_lower=ww<=lower+config.active_bound_tolerance;at_upper=ww>=upper-config.active_bound_tolerance
        free=~(at_lower|at_upper)
        if free.any():nu=-float(gg[free].mean())
        else:
            low=float(np.max(-gg[at_lower])) if at_lower.any() else -np.inf
            high=float(np.min(-gg[at_upper])) if at_upper.any() else np.inf
            nu=(low+high)/2 if np.isfinite([low,high]).all() else low if np.isfinite(low) else high if np.isfinite(high) else 0.
        reduced=gg+nu;violations=np.zeros(len(ww))
        violations[free]=np.abs(reduced[free]);violations[at_lower]=np.maximum(0.,-reduced[at_lower]);violations[at_upper]=np.maximum(0.,reduced[at_upper])
        lower_dual=np.where(at_lower,np.maximum(reduced,0.),0.);upper_dual=np.where(at_upper,np.maximum(-reduced,0.),0.)
        complementarity.extend(np.abs(lower_dual*(ww-lower)));complementarity.extend(np.abs(upper_dual*(upper-ww)))
        residuals.extend(violations);duals[side]=nu
    maximum=float(max(residuals,default=0.));comp=float(max(complementarity,default=0.))
    return dict(kkt_max_stationarity_violation=maximum,kkt_max_complementarity=comp,
        kkt_passed=maximum<=config.kkt_tolerance and comp<=config.kkt_tolerance,
        equality_multiplier_long=duals['long'],equality_multiplier_short=duals['short'])


@dataclass
class Allocation:
    method: str
    status: str
    weights: np.ndarray | None
    attempts: list[dict]
    robustness: dict


def allocate(mu,covariance,sides,tickers,method,config=WEIGHT_CONFIG):
    mu,sigma,long,short,lower,upper,covinfo=feasible_inputs(mu,covariance,sides,tickers,config)
    initial=equal_weights(sides,config)
    if method=='equal_weight':return Allocation(method,'success',initial,[],dict(initialization='equal_weight',solver_used=False))
    if method not in ('max_sharpe','mean_variance'):raise ValueError('Unknown approved allocation method.')
    starts=[('equal_weight',initial)]
    if method=='max_sharpe':starts.append(('return_oriented',return_oriented_start(mu,np.asarray(sides),tickers,config)))
    a=np.vstack([long.astype(float),short.astype(float)]);b=np.array([config.long_exposure,config.short_exposure])
    constraints={'type':'eq','fun':lambda w:a@w-b,'jac':lambda w:a}
    attempts=[];valid=[]
    try:baseline=objective_and_gradient(initial,mu,sigma,method,config)[0]
    except OptimizationUnavailable as error:
        return Allocation(method,'failed',None,[dict(start='equal_weight',valid=False,reason=str(error))],dict(reason='invalid_feasible_baseline'))
    for name,start in starts:
        record=dict(start=name,baseline_objective=baseline,solver_success=False,valid=False)
        try:
            initial_value=objective_and_gradient(start,mu,sigma,method,config)[0];record['initial_objective']=initial_value
            result=minimize(lambda w:-objective_and_gradient(w,mu,sigma,method,config)[0],start,
                jac=lambda w:-objective_and_gradient(w,mu,sigma,method,config)[1],method=config.solver,
                bounds=list(zip(lower,upper)),constraints=constraints,options={'ftol':config.solver_ftol,'maxiter':config.max_iterations,'disp':False})
            record.update(solver_success=bool(result.success),solver_status=int(result.status),message=str(result.message),iterations=int(result.nit),function_evaluations=int(result.nfev),gradient_evaluations=int(result.njev))
            checks=constraint_diagnostics(result.x,sides,config)
            value,gradient=objective_and_gradient(result.x,mu,sigma,method,config)
            kkt=kkt_diagnostics(result.x,-gradient,sides,config)
            record.update(solver_success=bool(result.success),solver_status=int(result.status),message=str(result.message),
                iterations=int(result.nit),function_evaluations=int(result.nfev),gradient_evaluations=int(result.njev),
                final_objective=value,improvement_over_equal_weight=value-baseline,**checks,**kkt)
            reasons=[]
            if not result.success:reasons.append('solver_not_converged')
            if not checks['valid']:reasons.append('independent_constraint_failure')
            if value<max(baseline,initial_value)-config.objective_tolerance:reasons.append('objective_underperforms_feasible_initialization')
            if method=='mean_variance' and not kkt['kkt_passed']:reasons.append('utility_first_order_check_failed')
            record['valid']=not reasons;record['reason']='|'.join(reasons) if reasons else 'accepted'
            if record['valid']:valid.append((value,name,np.array(result.x,copy=True)))
        except (OptimizationUnavailable,ValueError,FloatingPointError,np.linalg.LinAlgError) as error:
            record.update(valid=False,reason=type(error).__name__+': '+str(error))
        attempts.append(record)
    if not valid:return Allocation(method,'failed',None,attempts,dict(valid_starts=0,reason='no_converged_valid_solution; no Equal Weight fallback'))
    best=max(valid,key=lambda item:item[0]);values=[x[0] for x in valid];dispersion=max(values)-min(values)
    return Allocation(method,'success',best[2],attempts,dict(selected_start=best[1],valid_starts=len(valid),tested_starts=len(starts),
        objective_dispersion=dispersion,material_initialization_sensitivity=dispersion>config.initialization_sensitivity_tolerance,
        global_optimality_claimed=False,utility_strictly_concave=method=='mean_variance' and covinfo['minimum_eigenvalue']>covinfo['psd_tolerance']))


class SignedLongShortOptimizer:
    """Adapter to the existing LongShortOptimizer protocol; Risk must be ordered."""
    def __init__(self,config=WEIGHT_CONFIG):self.config=config
    def optimize(self,predictions,candidates,risk,*,as_of,strategy_id):
        if strategy_id not in STRATEGIES or risk.as_of!=as_of:raise OptimizationUnavailable('Explicit strategy/exact risk date required.')
        records=list(candidates);tickers=tuple(row['ticker'] for row in records)
        if tickers!=risk.tickers:raise OptimizationUnavailable('Pass the ordered candidate Risk subset.')
        mapping={row['ticker']:row for row in predictions}
        if len(mapping)!=len(predictions) or any(mapping[t]['date']!=as_of for t in tickers):raise OptimizationUnavailable('Prediction keys/dates mismatch.')
        mu=np.array([mapping[t]['prediction'] for t in tickers]);sigma,_=covariance_from_snapshot(risk)
        result=allocate(mu,sigma,[r['side'] for r in records],tickers,STRATEGIES[strategy_id][1],self.config)
        if result.status!='success':raise OptimizationUnavailable('No converged valid target portfolio.')
        return [dict(date=as_of,ticker=t,strategy_id=strategy_id,weight=float(w)) for t,w in zip(tickers,result.weights)]
