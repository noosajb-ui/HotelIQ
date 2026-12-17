"""Supplement to the original HotelIQ analysis. Run in the extracted project folder."""
from pathlib import Path
import json, numpy as np, pandas as pd
from scipy.special import expit
from scipy.stats import norm, chi2_contingency
from sklearn.metrics import roc_auc_score,brier_score_loss,confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
r=json.loads((P/'results.json').read_text())
raw=pd.read_csv(P/'hotel_bookings.csv')
d=pd.read_csv(P/'hotels_cleaned.csv')
a=d[(d.guests>0)&(d.adr>=0)].copy()
s=pd.read_csv(P/'scored_test.csv')
assert len(a)==r['analysis_count'] and len(s)==r['split'][2]
assert abs((a.adr*a.nights).sum()-r['value'])<.01
assert abs((s.probability*s.value).sum()-r['test_exposure'])<.01
def desc(c):
 x=a[c]; return dict(n=len(x),mean=x.mean(),std=x.std(),min=x.min(),q1=x.quantile(.25),median=x.median(),q3=x.quantile(.75),max=x.max())
out={'desc':{c:desc(c) for c in ['lead_time','adr','nights','guests','value']},
 'hotel':a.groupby('hotel').is_canceled.agg(['size','sum','mean']).reset_index().to_dict('records'),
 'deposit':a.groupby('deposit_type').is_canceled.agg(['size','sum','mean']).reset_index().to_dict('records'),
 'channel':a.groupby('distribution_channel').is_canceled.agg(['size','sum','mean']).reset_index().to_dict('records'),
 'monthly':a.groupby('arrival_date_month').is_canceled.agg(['size','sum','mean']).reset_index().to_dict('records'),
 'zero_value':int(a.value.eq(0).sum()),'max_adr':float(a.adr.max()),'analysis_canceled':int(a.is_canceled.sum()),'non_canceled':int((1-a.is_canceled).sum()),
 'test_canceled_value':float((s.value*s.is_canceled).sum()),'bands':s.prob_band.value_counts().sort_index().to_dict(),'priorities':s.priority.value_counts().sort_index().to_dict()}
out['channel_sensitivity']=list(chi2_contingency(pd.crosstab(a[a.distribution_channel!='Undefined'].distribution_channel,a[a.distribution_channel!='Undefined'].is_canceled))[:3])
# Exploratory adjusted logistic regression, separate from predictive benchmark.
# Newton/IRLS with scaled interpretable continuous covariates, no penalties.
names=['Intercept','Lead time (per 30 days)','City hotel (vs resort)','ADR (per EUR 50)','Nights (per night)','Guests (per guest)','Repeated guest (vs new)','Previous cancellation (any vs none)']
X=np.column_stack([np.ones(len(a)),a.lead_time/30,(a.hotel=='City Hotel').astype(int),a.adr/50,a.nights,a.guests,a.is_repeated_guest,(a.previous_cancellations>0).astype(int)])
y=a.is_canceled.to_numpy();b=np.zeros(X.shape[1])
for i in range(40):
 p=expit(X@b); w=p*(1-p); H=X.T@(X*w[:,None]); delta=np.linalg.solve(H,X.T@(y-p)); b=b+delta
 if np.max(np.abs(delta))<1e-9: break
else: raise RuntimeError('IRLS failed to converge')
p=expit(X@b); w=p*(1-p); H=X.T@(X*w[:,None]); se=np.sqrt(np.diag(np.linalg.inv(H)))
out['logit']=[dict(variable=n,beta=float(v),odds_ratio=float(np.exp(v)),lo=float(np.exp(v-1.96*e)),hi=float(np.exp(v+1.96*e)),p=float(2*norm.sf(abs(v/e)))) for n,v,e in zip(names,b,se)]
# Segment diagnostic only, not a comprehensive fairness audit.
sub=[]
for name,g in s.groupby('hotel'):
 y=g.is_canceled; p=g.probability; tn,fp,fn,tp=confusion_matrix(y,p>=.5,labels=[0,1]).ravel()
 sub.append(dict(hotel=name,n=len(g),rate=y.mean(),mean_p=p.mean(),auc=roc_auc_score(y,p),recall=tp/(tp+fn),fpr=fp/(tn+fp),brier=brier_score_loss(y,p)))
out['subgroup']=sub
bins=pd.qcut(s.probability,10,duplicates='drop');cal=s.groupby(bins,observed=True).agg(pred=('probability','mean'),observed=('is_canceled','mean'),n=('probability','size'));out['calibration']=cal.to_dict('records')
(P/'supplemental_results.json').write_text(json.dumps(out,indent=2,default=float))
# Executive chart style
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
green='#294438'; gold='#B09050'; red='#A86257'
fig,ax=plt.subplots(1,2,figsize=(9,3.1),layout='constrained')
for k,c,l in [(0,green,'Not canceled'),(1,red,'Canceled')]:
 tmp=a[a.is_canceled==k]
 ax[0].hist(tmp.lead_time,bins=np.arange(0,751,25),density=True,histtype='step',linewidth=1.7,color=c,label=l)
ax[0].set(xlabel='Lead time (days)',ylabel='Density');ax[0].legend(frameon=False)
groups=[a[a.is_canceled==k].adr for k in [0,1]]
ax[1].boxplot(groups,showfliers=False,tick_labels=['Not canceled','Canceled'],patch_artist=True,boxprops={'facecolor':'#e6dbc3'},medianprops={'color':green,'linewidth':2})
ax[1].set(ylabel='ADR (EUR)',title='Outliers hidden for readability')
fig.savefig(P/'eda_distribution.png',dpi=190);plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(9,3.2),layout='constrained')
m=a.groupby('arrival_date_month').is_canceled.mean().reindex(['January','February','March','April','May','June','July','August','September','October','November','December'])
ax[0].plot(range(12),100*m,color=green,marker='o');ax[0].set_xticks(range(12),[x[:3] for x in m.index],rotation=45);ax[0].set_ylabel('Cancellation rate (%)');ax[0].set_ylim(0,55)
dep=a.groupby('deposit_type').is_canceled.mean().sort_values();ax[1].barh(dep.index,dep*100,color=[green,gold,red]);ax[1].set_xlabel('Cancellation rate (%)');ax[1].set_xlim(0,110)
for i,v in enumerate(dep*100):ax[1].text(v+1,i,f'{v:.1f}%',va='center')
fig.savefig(P/'eda_patterns.png',dpi=190);plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(9,3.3),layout='constrained')
for name,g in s.groupby('hotel'):
 pass
ax[0].plot([0,1],[0,1],'--',color='#999999',label='Ideal');ax[0].plot(cal.pred,cal.observed,'o-',color=green,label='Random forest');ax[0].set(xlabel='Mean predicted probability',ylabel='Observed cancellation rate',xlim=(0,1),ylim=(0,1));ax[0].legend(frameon=False)
cm=np.array(r['models']['Random forest']['confusion']);ax[1].imshow(cm,cmap='Greens');ax[1].set_xticks([0,1],['Not canceled','Canceled']);ax[1].set_yticks([0,1],['Not canceled','Canceled']);ax[1].set(xlabel='Predicted',ylabel='Actual')
for (i,j),v in np.ndenumerate(cm):ax[1].text(j,i,f'{v:,}',ha='center',va='center',color='white' if v>8000 else 'black',fontweight='bold')
fig.savefig(P/'model_checks.png',dpi=190);plt.close(fig)
