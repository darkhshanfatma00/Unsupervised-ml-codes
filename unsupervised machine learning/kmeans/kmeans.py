from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_samples,silhouette_score
import pandas as pd 
import matplotlib.pyplot as plt

data=pd.DataFrame({
     "Annual_Spending": [12, 15, 18, 65, 70, 75, 35, 40, 42, 80, 20, 45],
    "Purchases": [2, 3, 2, 7, 8, 7, 4, 5, 4, 9, 3, 5]
})

data=data[["Annual_Spending","Purchases"]]
scaler=StandardScaler()
data_scaled=scaler.fit_transform(data)

model=KMeans(n_clusters=3,n_init=10,random_state=42)
data["clusters"]=model.fit_predict(data_scaled)
data["lables"]=model.labels_
print("centroids:",model.cluster_centers_)
print("inertia:",model.inertia_)
print(data)



# elbow method ,silhouette_samples,silhouette_score

inertia=[]
scores=[]
for k in range(1,8):
    model1=KMeans(n_clusters=k,n_init=10,random_state=42)
    data["clusters"]=model1.fit_predict(data_scaled)
    inertia.append(model1.inertia_)
    if k>=2:
        scores.append(silhouette_score(data_scaled,data["clusters"]))

    
sample=silhouette_samples(data_scaled,data["clusters"])

print("inertia",inertia)

print("individuals score:",sample)
print("avg score:",scores)
plt.plot(range(1,8),inertia,marker="o")
plt.xlabel("K values")
plt.ylabel("inertia")
plt.title("elbow method")
plt.show()




