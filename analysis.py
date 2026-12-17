from sklearn.frozen import FrozenEstimator
import pandas as pd, numpy as np, json, joblib
from pathlib import Path
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,brier_score_loss,confusion_matrix
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
raw=pd.read_csv(P/'hotel_bookings.csv'); d=raw.copy(); d.children=d.children.fillna(0);d.country=d.country.fillna('Unknown');d.agent=d.agent.fillna(-1);d['nights']=d.stays_in_week_nights+d.stays_in_weekend_nights;d['guests']=d.adults+d.children+d.babies;d['value']=d.adr*d.nights;d.loc[d.adr<0,'value']=np.nan;d['arrival']=pd.to_datetime(d.arrival_date_year.astype(str)+' '+d.arrival_date_month+' '+d.arrival_date_day_of_month.astype(str));d['booking_date']=d.arrival-pd.to_timedelta(d.lead_time,unit='D');d['valid']=d.guests.gt(0);d.to_csv(P/'hotels_cleaned.csv',index=False)
a=d[d.valid].copy(); features=['hotel','lead_time','arrival_date_month','nights','guests','meal','market_segment','distribution_channel','is_repeated_guest','previous_cancellations','previous_bookings_not_canceled','reserved_room_type','deposit_type','customer_type','adr']; a=a[a.adr.ge(0)].copy();X=a[features];y=a.is_canceled;groups=pd.util.hash_pandas_object(X,index=False); # group identical predictors to avoid cross-split overlap
from sklearn.model_selection import GroupShuffleSplit
tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,y,groups)); tr0,va0=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=43).split(X.iloc[tr],y.iloc[tr],groups.iloc[tr]));train=tr[tr0];val=tr[va0]; cats=X.select_dtypes('object').columns.tolist();nums=[c for c in features if c not in cats];pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats),('num',StandardScaler(),nums)])
models={'Logistic regression':(LogisticRegression(max_iter=500),{'logisticregression__C':[.1,1]}),'Decision tree':(DecisionTreeClassifier(random_state=42),{'decisiontreeclassifier__max_depth':[8,15]}),'Random forest':(RandomForestClassifier(n_estimators=20,n_jobs=1,random_state=42),{'randomforestclassifier__max_depth':[8,12]})}; results={}; fitted={}; probs={}; validation={};
def metrics(y,p):
 z=p>=.5;return dict(accuracy=accuracy_score(y,z),precision=precision_score(y,z),recall=recall_score(y,z),f1=f1_score(y,z),auc=roc_auc_score(y,p),brier=brier_score_loss(y,p),confusion=confusion_matrix(y,z).tolist())
for name,(m,grid) in models.items():
 g=GridSearchCV(make_pipeline(pre,m),grid,cv=StratifiedGroupKFold(3,shuffle=True,random_state=42),scoring='roc_auc',n_jobs=2);g.fit(X.iloc[train],y.iloc[train],groups=groups.iloc[train]); model=CalibratedClassifierCV(FrozenEstimator(g.best_estimator_),method='sigmoid');model.fit(X.iloc[val],y.iloc[val]);p=model.predict_proba(X.iloc[te])[:,1];v=model.predict_proba(X.iloc[val])[:,1];results[name]=dict(metrics(y.iloc[te],p),params=g.best_params_,cv_auc=g.best_score_);validation[name]=metrics(y.iloc[val],v);fitted[name]=model;probs[name]=p;print(name,results[name],flush=True)
# select using validation only; calibration and selection share validation, test held out
best=min(validation,key=lambda k:validation[k]['brier']);model=fitted[best];joblib.dump(model,P/'model.joblib');p=probs[best];v=model.predict_proba(X.iloc[val])[:,1];pt=np.quantile(v,[1/3,2/3]);ft=np.quantile(a.iloc[train].value,[1/3,2/3]);s=a.iloc[te][['hotel','arrival','value','is_canceled']].copy();s['probability']=p;s['exposure']=s.value*p;s['prob_band']=np.digitize(p,pt);s['value_band']=np.digitize(s.value,ft);s['priority']=np.array([[4,4,3],[4,3,2],[3,2,1]])[s.prob_band,s.value_band];s.to_csv(P/'scored_test.csv',index=False);den=(s.value*s.is_canceled).sum();coverage=[]
for q in [.05,.1,.2,.3,.5,1]:
 n=int(np.ceil(len(s)*q));row={'fraction':q};
 for key,order,asc in [('probability',['probability'],False),('financial',['exposure'],False),('hybrid',['priority','exposure'],[True,False])]:
  top=s.sort_values(order,ascending=asc).head(n);row[key]=float((top.value*top.is_canceled).sum()/den);row[key+'_false_alert']=float(1-top.is_canceled.mean())
 coverage.append(row)
stats={}
for c in ['hotel','deposit_type','distribution_channel']:
 t=pd.crosstab(a[c],a.is_canceled);chi,pv,df,_=chi2_contingency(t);stats[c]={'chi2':chi,'p':pv,'df':df,'cramers_v':float(np.sqrt(chi/(t.values.sum()*min(t.shape[0]-1,t.shape[1]-1))))}
u=a[a.is_canceled==1].lead_time;w=a[a.is_canceled==0].lead_time;t,pv=ttest_ind(u,w,equal_var=False);stats['lead_time']={'t':t,'p':pv,'mean_canceled':u.mean(),'mean_other':w.mean(),'cohen_d':float((u.mean()-w.mean())/np.sqrt((u.var()+w.var())/2))}
summary={'raw_count':len(raw),'raw_canceled':int(raw.is_canceled.sum()),'missing':raw.isna().sum().to_dict(),'duplicates':int(raw.duplicated().sum()),'no_guests':int((~d.valid).sum()),'negative_adr':int((d.adr<0).sum()),'analysis_count':len(a),'dedup_rate':float(raw.drop_duplicates().is_canceled.mean()),'raw_rate':float(raw.is_canceled.mean()),'clean_rate':float(a.is_canceled.mean()),'value':float(a.value.sum()),'canceled_value':float((a.value*a.is_canceled).sum()),'test_exposure':float(s.exposure.sum()),'frci':float(s.nlargest(int(np.ceil(len(s)*.1)),'exposure').exposure.sum()/s.exposure.sum()),'split':[len(train),len(val),len(te)],'models':results,'validation':validation,'best':best,'prob_thresholds':pt.tolist(),'value_thresholds':ft.tolist(),'coverage':coverage,'stats':stats,'features':features,'hotel_rates':a.groupby('hotel').is_canceled.mean().to_dict()};(P/'results.json').write_text(json.dumps(summary,indent=2,default=float));
for col in ['hotel','deposit_type','distribution_channel','arrival_date_month']:
 g=a.groupby(col).is_canceled.mean().sort_values();fig,ax=plt.subplots(figsize=(8,3.5));g.mul(100).plot.bar(ax=ax,color='#426b56');ax.set_ylabel('Cancellation rate (%)');ax.set_xlabel('');fig.tight_layout();fig.savefig(P/(col+'.png'),dpi=140);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4));c=pd.DataFrame(coverage);ax.plot(c.fraction*100,c[['probability','financial','hybrid']]*100,marker='o');ax.legend(['Probability','Financial','Hybrid']);ax.set(xlabel='Bookings targeted (%)',ylabel='Canceled booking value covered (%)');fig.tight_layout();fig.savefig(P/'coverage.png',dpi=140)
