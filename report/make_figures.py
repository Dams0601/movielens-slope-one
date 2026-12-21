import numpy as np
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
  "axes.edgecolor":"#8a8a85","axes.labelcolor":"#2b2b29","xtick.color":"#555","ytick.color":"#555",
  "axes.grid":True,"grid.color":"#e6e5e0","grid.linewidth":0.6,"axes.axisbelow":True,"legend.frameon":False,
  "lines.linewidth":2,"savefig.bbox":"tight"})
BLUE,ORANGE,AQUA,YELLOW,GRAY="#2a78d6","#eb6834","#1baf7a","#eda100","#8a8a85"
INK="#2b2b29"
R=np.load(sys.argv[1])
n_item=(~np.isnan(R)).sum(0)

# Fig 1: ratings per movie
fig,ax=plt.subplots(figsize=(3.4,2.2))
bins=np.arange(1,22)
c=np.bincount(np.minimum(n_item,21))[1:22]
ax.bar(bins,c,width=0.8,color=BLUE,edgecolor="white",linewidth=1)
ax.set_xticks([1,5,10,15,21]); ax.set_xticklabels(["1","5","10","15","21+"])
ax.set_xlabel("ratings per movie (train)"); ax.set_ylabel("number of movies")
ax.axvline(3,color=INK,lw=1,ls="--"); ax.text(3.4,c.max()*0.92,"median = 3",color=INK)
fig.savefig("figures/ratings_per_movie.pdf")

# Fig 2: ALS grid (validation)
lam=[1,5,10,20,50]
als={5:[1.0482,0.9042,0.8720,0.8715,0.8715],10:[1.0983,0.9010,0.8704,0.8715,0.8715],
     20:[1.0097,0.8862,0.8700,0.8715,0.8715],50:[0.9047,0.8733,0.8697,0.8715,0.8715]}
fig,ax=plt.subplots(figsize=(3.4,2.2))
for (k,v),col in zip(als.items(),[BLUE,ORANGE,AQUA,YELLOW]):
    ax.plot(lam,v,marker="o",ms=4,color=col,label=f"k = {k}")
ax.axhline(0.8715,color=GRAY,lw=1,ls="--"); ax.text(1.05,0.8755,"biases only",color="#555",fontsize=8)
ax.set_xscale("log"); ax.set_xticks(lam); ax.set_xticklabels(lam); ax.set_ylim(0.86,0.95)
ax.set_xlabel("ALS regularisation λ"); ax.set_ylabel("validation RMSE"); ax.legend(ncol=2,fontsize=8)
fig.savefig("figures/als_grid.pdf")

# Fig 3: lambda curve
L=[0,50,100,200,400,800,1600]; x=np.arange(len(L))
raw=[0.9484,0.9104,0.9275,0.9506,0.9743,0.9938,1.0075]
res=[0.9407,0.8743,0.8694,0.8675,0.8675,0.8685,0.8696]
fig,ax=plt.subplots(figsize=(3.4,2.2))
ax.plot(x,raw,marker="o",ms=4,color=ORANGE,label="raw ratings")
ax.plot(x,res,marker="o",ms=4,color=BLUE,label="bias residuals (ours)")
ax.axhline(0.8715,color=GRAY,lw=1,ls="--"); ax.text(4.2,0.877,"biases only",color="#555",fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(L); ax.set_ylim(0.85,1.02)
ax.set_xlabel("shrinkage λ"); ax.set_ylabel("validation RMSE"); ax.legend(fontsize=8,loc="upper left")
fig.savefig("figures/lambda_curve.pdf")

# Fig 4: popularity buckets (test)
labs=["1–2","3–5","6–20","21+"]
d={"Biases":[0.9452,0.8883,0.8681,0.8550],
   "Weighted Slope One (paper)":[1.1495,0.9758,0.9024,0.8514],
   "Biases + ALS":[0.9442,0.8865,0.8652,0.8468],
   "Adapted Slope One (ours)":[0.9378,0.8819,0.8648,0.8430]}
cols=[GRAY,ORANGE,AQUA,BLUE]
fig,ax=plt.subplots(figsize=(7,2.3))
w=0.2; xx=np.arange(4)
for j,((name,v),col) in enumerate(zip(d.items(),cols)):
    ax.bar(xx+(j-1.5)*w,v,w*0.92,color=col,label=name,edgecolor="white",linewidth=0.8)
ax.set_xticks(xx); ax.set_xticklabels([f"{l} ratings\n(n = {n})" for l,n in zip(labs,[3488,4315,12468,11327])])
ax.set_ylim(0.8,1.17); ax.set_ylabel("test RMSE"); ax.legend(ncol=4,fontsize=8,loc="upper center",bbox_to_anchor=(0.5,1.18))
ax.set_xlabel("number of training ratings of the movie")
fig.savefig("figures/popularity.pdf")
print("ok")
