"""Binary scoring with explicit undefined denominators."""
import numpy as np
def binary_metrics(labels,predictions):
 y=np.asarray(labels);p=np.asarray(predictions)
 if y.shape!=p.shape or y.ndim!=1 or not np.isin(y,[0,1]).all() or not np.isin(p,[0,1]).all():raise ValueError('Invalid binary labels')
 cm=np.array([[np.sum((y==i)&(p==j)) for j in range(2)] for i in range(2)])
 def ratio(a,b):return float(a/b) if b else None
 recall=[ratio(cm[i,i],cm[i].sum()) for i in range(2)]
 return dict(classes=['rest','movement'],confusion=cm.tolist(),recall=recall,balanced_accuracy=float(np.mean(recall)) if all(v is not None for v in recall) else None,precision=ratio(cm[1,1],cm[:,1].sum()),false_positive_rate=ratio(cm[0,1],cm[0].sum()))
def check_boundaries(saved,expected,configuration,expected_configuration):
 if saved!=expected or any(b['run']!=4 for b in saved):raise ValueError('Training boundaries differ')
 if configuration!=expected_configuration:raise ValueError('Preprocessing differs')
