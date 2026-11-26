"""Point-in-time alignment, deterministic ranking and monthly beta clustering."""
from dataclasses import asdict
from datetime import date

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .config import PORTFOLIO_CONFIG
from ..risk.ff3 import FACTOR_NAMES,UNITS,validate_covariance
from ..data.universe import normalize_symbol

BETA_COLUMNS=('beta_mkt','beta_smb','beta_hml')
METHODS=('none','pca_kmeans')


class CandidateUnavailable(ValueError):pass


def validate_config(config):
    if min(config.long_candidates,config.short_candidates,config.kmeans_clusters)<1:raise ValueError('Positive candidate counts and clusters required.')
    if config.long_candidates%config.kmeans_clusters or config.short_candidates%config.kmeans_clusters:
        raise ValueError('Initial side quotas must divide equally among clusters.')
    if config.pca_components!=2 or config.kmeans_n_init<1:raise ValueError('Initial clustering requires two PCA components and positive n_init.')


def align_inputs(predictions,risk,as_of):
    """No label columns are read; the final unscored forecast remains usable."""
    if type(as_of) is not date or risk.as_of!=as_of:raise ValueError('Risk and Alpha decision dates must match exactly.')
    if risk.factor_names!=FACTOR_NAMES or risk.return_unit!=UNITS:raise ValueError('Unexpected Risk factor order/units.')
    if risk.assumed_available_on is None or risk.assumed_available_on>=as_of or risk.window_end is None or risk.window_end>=as_of:
        raise ValueError('Risk information unavailable by the decision cutoff.')
    validate_covariance(risk.factor_covariance)
    frame=pd.DataFrame(predictions).copy()
    required={'date','ticker','prediction','available_on','feature_observed_through','units','experiment_completion'}
    if not required.issubset(frame):raise ValueError('Missing saved prediction metadata.')
    if not pd.to_datetime(frame.date).dt.date.eq(as_of).all():raise ValueError('Prediction date substitution is forbidden.')
    if frame.ticker.duplicated().any() or len(set(risk.tickers))!=len(risk.tickers):raise ValueError('Duplicate ticker keys.')
    if not frame.units.eq('decimal_price_return').all():raise ValueError('Expected predicted decimal price returns, not dimensionless scores.')
    if not frame.experiment_completion.eq('complete').all():raise ValueError('Only complete saved Alpha streams are accepted.')
    names=set(frame.ticker)|set(risk.tickers)|{t for t,_ in risk.unavailable_tickers}
    if any(not isinstance(t,str) or normalize_symbol(t)!=t for t in names):raise ValueError('Noncanonical ticker; no silent aliases.')
    lookup=frame.set_index('ticker');beta=np.asarray(risk.betas,dtype=float);specific=np.asarray(risk.residual_variances,dtype=float)
    if beta.shape!=(len(risk.tickers),3) or specific.shape!=(len(risk.tickers),):raise ValueError('Risk dimensions mismatch.')
    if len(risk.observation_counts)!=len(risk.tickers):raise ValueError('Risk nobs metadata missing.')
    positions={t:i for i,t in enumerate(risk.tickers)};unavailable=dict(risk.unavailable_tickers)
    aligned=[];excluded=[]
    for ticker in sorted(names):
        reasons=[];row=lookup.loc[ticker] if ticker in lookup.index else None
        if row is None:reasons.append('missing_alpha_row')
        else:
            value=row.prediction
            if pd.isna(value) or not np.isfinite(value):reasons.append('nonfinite_prediction')
            available=pd.Timestamp(row.available_on).date() if pd.notna(row.available_on) else None
            observed=pd.Timestamp(row.feature_observed_through).date() if pd.notna(row.feature_observed_through) else None
            if available is None or available>as_of:reasons.append('alpha_unavailable')
            if observed is None or observed>=as_of:reasons.append('feature_information_not_prior_session')
            for boundary in ('train_label_end','validation_label_end'):
                if boundary in row and pd.notna(row[boundary]) and pd.Timestamp(row[boundary]).date()>=as_of:
                    reasons.append(boundary+'_not_prior_decision')
        if ticker not in positions:reasons.append('risk_'+unavailable.get(ticker,'missing_estimate'))
        else:
            i=positions[ticker]
            if risk.observation_counts[i]<24:reasons.append('risk_insufficient_observations')
            if not np.isfinite(beta[i]).all() or not np.isfinite(specific[i]) or specific[i]<0:reasons.append('nonfinite_or_invalid_risk')
        if reasons:
            excluded.append(dict(date=as_of,ticker=ticker,reasons='|'.join(reasons)));continue
        i=positions[ticker]
        aligned.append(dict(date=as_of,ticker=ticker,prediction=float(row.prediction),
            alpha_available_on=available,feature_observed_through=observed,
            **dict(zip(BETA_COLUMNS,map(float,beta[i]))),specific_variance=float(specific[i]),risk_nobs=int(risk.observation_counts[i]),
            train_label_end=pd.Timestamp(row.train_label_end).date() if 'train_label_end' in row and pd.notna(row.train_label_end) else None,
            validation_label_end=pd.Timestamp(row.validation_label_end).date() if 'validation_label_end' in row and pd.notna(row.validation_label_end) else None,
            risk_window_start=risk.window_start,risk_window_end=risk.window_end,risk_assumed_available_on=risk.assumed_available_on,
            ff3_availability_verified=risk.availability_verified,execution_date=None,units='decimal_price_return'))
    return pd.DataFrame(aligned),pd.DataFrame(excluded,columns=['date','ticker','reasons'])


def rank_universe(frame):
    if 'date' not in frame or frame.date.nunique()!=1:raise ValueError('Exactly one decision-date cross-section is required.')
    if frame.ticker.duplicated().any() or not np.isfinite(frame.prediction).all():raise ValueError('Rank unique finite tickers.')
    result=frame.sort_values(['prediction','ticker'],ascending=[False,True],kind='stable').copy()
    result['global_rank']=np.arange(1,len(result)+1)
    if 'cluster' in result:result['within_cluster_rank']=result.groupby('cluster').cumcount()+1
    else:result['within_cluster_rank']=None
    return result


def cluster_month(frame,config=PORTFOLIO_CONFIG):
    validate_config(config)
    if frame.date.nunique()!=1 or frame.ticker.duplicated().any():raise ValueError('Cluster only one unique-ticker decision cross-section.')
    own=frame.sort_values('ticker').copy()
    x=own[list(BETA_COLUMNS)].to_numpy(dtype=float)
    if len(own)<config.kmeans_clusters or not np.isfinite(x).all():raise CandidateUnavailable('Insufficient valid beta observations for clustering.')
    scaler=StandardScaler();z=scaler.fit_transform(x)
    if np.linalg.matrix_rank(z)<config.pca_components:raise CandidateUnavailable('Degenerate beta cross-section; two PCA components unavailable.')
    pca=PCA(n_components=config.pca_components,svd_solver=config.pca_solver)
    coords=pca.fit_transform(z)
    model=KMeans(n_clusters=config.kmeans_clusters,init=config.kmeans_init,n_init=config.kmeans_n_init,
        random_state=config.random_seed,algorithm=config.kmeans_algorithm)
    labels=model.fit_predict(coords)
    if len(np.unique(labels))!=config.kmeans_clusters:raise CandidateUnavailable('Requested number of distinct clusters unavailable.')
    for j,name in enumerate(BETA_COLUMNS):own['standardized_'+name]=z[:,j]
    own['pc1']=coords[:,0];own['pc2']=coords[:,1];own['cluster']=labels
    silhouette=float(silhouette_score(coords,labels))
    metadata=dict(scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),
        pca_loadings=pca.components_.tolist(),pca_mean=pca.mean_.tolist(),explained_variance_ratio=pca.explained_variance_ratio_.tolist(),
        cluster_centers=model.cluster_centers_.tolist(),cluster_sizes={str(k):int((labels==k).sum()) for k in range(config.kmeans_clusters)},
        silhouette=silhouette,inertia=float(model.inertia_),configuration=asdict(config),
        feature_order=list(BETA_COLUMNS),cluster_identity='local_to_decision_date')
    return rank_universe(own),metadata


def choose_global(frame,config=PORTFOLIO_CONFIG):
    if len(frame)<config.long_candidates+config.short_candidates:raise CandidateUnavailable('Universe cannot supply disjoint requested long/short totals.')
    ranked=rank_universe(frame)
    long=ranked.head(config.long_candidates).assign(side='long')
    short=ranked.tail(config.short_candidates).iloc[::-1].assign(side='short')
    return pd.concat([long,short],ignore_index=True).assign(method='none')


def choose_clustered(frame,config=PORTFOLIO_CONFIG):
    validate_config(config)
    if len(frame)<config.long_candidates+config.short_candidates:raise CandidateUnavailable('Universe cannot supply disjoint requested long/short totals.')
    ranked=rank_universe(frame);chosen={};quotas=[];events=[]
    requested_l=config.long_candidates//config.kmeans_clusters;requested_s=config.short_candidates//config.kmeans_clusters
    for cluster in range(config.kmeans_clusters):
        group=ranked[ranked.cluster.eq(cluster)]
        n=len(group);base_l=min(requested_l,n//2);base_s=min(requested_s,n//2)
        for ticker in group.head(base_l).ticker:chosen[ticker]='long'
        for ticker in group.tail(base_s).ticker:chosen[ticker]='short'
        quotas.append(dict(cluster=cluster,size=n,requested_long=requested_l,requested_short=requested_s,
            base_long=base_l,base_short=base_s,actual_long=base_l,actual_short=base_s))
    remaining={'long':config.long_candidates-sum(v=='long' for v in chosen.values()),
               'short':config.short_candidates-sum(v=='short' for v in chosen.values())}
    while max(remaining.values())>0:
        # Larger deficit first, long on ties; best remaining rank for that side.
        side='long' if remaining['long']>=remaining['short'] else 'short'
        pool=ranked[~ranked.ticker.isin(chosen)]
        if pool.empty:raise CandidateUnavailable('Quota redistribution exhausted disjoint capacity.')
        row=pool.iloc[0] if side=='long' else pool.iloc[-1]
        cluster=int(row.cluster);before=quotas[cluster]['size']-quotas[cluster]['actual_long']-quotas[cluster]['actual_short']
        chosen[row.ticker]=side;remaining[side]-=1;quotas[cluster]['actual_'+side]+=1
        events.append(dict(event=len(events)+1,ticker=row.ticker,side=side,recipient_cluster=cluster,
            global_rank=int(row.global_rank),capacity_before=before,capacity_after=before-1,
            reason='redistribute_unfilled_small_cluster_quota_by_current_global_alpha_rank'))
    result=ranked[ranked.ticker.isin(chosen)].copy();result['side']=result.ticker.map(chosen);result['method']='pca_kmeans'
    result['side_order']=result.side.map({'long':0,'short':1})
    result['order_rank']=np.where(result.side.eq('long'),result.global_rank,-result.global_rank)
    result=result.sort_values(['side_order','order_rank']).drop(columns=['side_order','order_rank']).reset_index(drop=True)
    if result.ticker.duplicated().any() or result.side.eq('long').sum()!=config.long_candidates or result.side.eq('short').sum()!=config.short_candidates:
        raise CandidateUnavailable('Candidate count/disjointness invariant failed.')
    return result,pd.DataFrame(quotas),pd.DataFrame(events,columns=['event','ticker','side','recipient_cluster','global_rank','capacity_before','capacity_after','reason'])


class AlphaRiskCandidateSelector:
    """Implements existing CandidateSelector protocol; diagnostics remain separate."""
    def __init__(self,config=PORTFOLIO_CONFIG):self.config=config
    def select(self,predictions,risk,*,as_of,diversification):
        aligned,_=align_inputs(predictions,risk,as_of)
        if diversification=='none':selection=choose_global(aligned,self.config)
        elif diversification=='pca_kmeans':selection=choose_clustered(cluster_month(aligned,self.config)[0],self.config)[0]
        else:raise ValueError('Explicit selection method must be none or pca_kmeans.')
        return selection[['date','ticker','side']].to_dict('records')
