import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({"font.size":8,"font.family":"serif","axes.spines.top":False,"axes.spines.right":False})
L=["32K","64K","128K"]
acc=[("Full cache",[88.7,86.7,77.3],"#333333"),
("FP8 (50%)",[89.2,86.3,76.8],"#1f77b4"),
("KIVI-4 (31%)",[89.2,86.5,78.0],"#4a9fd9"),
("KIVI-2 (19%)",[86.1,80.4,64.2],"#9ecae1"),
("SnapKV q-aware 50%",[88.1,86.0,77.7],"#2ca02c"),
("SnapKV q-aware 25%",[88.3,84.3,74.1],"#98df8a"),
("SnapKV q-blind 50%",[68.1,57.5,44.4],"#d62728"),
("SnapKV q-blind 25%",[46.4,36.2,30.0],"#ff9896"),
("DuoAttn 50%",[85.2,81.2,67.7],"#9467bd"),
("DuoAttn 25%",[42.6,35.1,7.9],"#c5b0d5")]
fig,ax=plt.subplots(figsize=(7.0,2.3))
n=len(acc); w=0.8/n; x=np.arange(3)
for i,(lab,v,c) in enumerate(acc):
    ax.bar(x+(i-n/2+0.5)*w,v,w,label=lab,color=c,edgecolor="white",linewidth=0.3)
ax.set_xticks(x); ax.set_xticklabels(L); ax.set_ylabel("RULER accuracy (%)"); ax.set_ylim(0,100)
ax.legend(ncol=5,fontsize=6.5,frameon=False,loc="upper center",bbox_to_anchor=(0.5,1.28))
ax.yaxis.grid(True,color="#dddddd",linewidth=0.5); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("fig_accuracy.pdf",bbox_inches="tight")
# throughput
meth=[("SnapKV 50%",[2.00,1.97,1.92]),("SnapKV 25%",[3.48,3.95,3.89]),("DuoAttn 50%",[1.81,1.84,1.86]),("DuoAttn 25%",[3.26,3.48,3.52]),("KIVI-4",[1.55,1.53,1.47]),("KIVI-2",[1.92,1.84,1.82])]
b1=[("SnapKV 50%",[0.99,0.99,1.38]),("SnapKV 25%",[1.01,0.99,1.38]),("DuoAttn 50%",[0.84,0.86,0.87]),("DuoAttn 25%",[None]*3),("KIVI-4",[0.47,0.58,0.81]),("KIVI-2",[0.48,0.59,0.69])]
cols=["#2ca02c","#98df8a","#9467bd","#c5b0d5","#4a9fd9","#9ecae1"]
fig,ax=plt.subplots(figsize=(3.4,2.1))
m=len(meth); w=0.8/m
for i,((lab,v),c) in enumerate(zip(meth,cols)):
    ax.bar(x+(i-m/2+0.5)*w,v,w,label=lab,color=c,edgecolor="white",linewidth=0.3)
    bv=b1[i][1]
    if bv[0] is not None: ax.scatter(x+(i-m/2+0.5)*w,bv,marker="_",s=40,color="black",zorder=3,linewidths=1.2)
ax.axhline(1,color="#888888",linewidth=0.6,linestyle="--")
ax.set_xticks(x); ax.set_xticklabels(L); ax.set_ylabel("Speedup vs own full cache")
ax.legend(ncol=3,fontsize=6,frameon=False,loc="upper center",bbox_to_anchor=(0.5,1.3))
ax.yaxis.grid(True,color="#dddddd",linewidth=0.5); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("fig_throughput.pdf",bbox_inches="tight")
