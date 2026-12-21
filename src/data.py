"""Download, verify and validate the public UCI survey dataset."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import shutil
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://archive.ics.uci.edu/static/public/891/data.csv"
TARGET = "Diabetes_binary"
FEATURES = ["HighBP","HighChol","CholCheck","BMI","Smoker","Stroke",
"HeartDiseaseorAttack","PhysActivity","Fruits","Veggies","HvyAlcoholConsump",
"AnyHealthcare","NoDocbcCost","GenHlth","MentHlth","PhysHlth","DiffWalk",
"Sex","Age","Education","Income"]
LABELS = dict(zip(FEATURES, ["High blood pressure","High cholesterol","Recent cholesterol check",
"BMI","Smoking history","Stroke history","Heart disease / attack","Physical activity",
"Fruit consumption","Vegetable consumption","Heavy alcohol consumption","Healthcare access",
"Cost barrier to doctor","General health (1–5)","Poor mental health days",
"Poor physical health days","Difficulty walking","Reported sex","Age category",
"Education category","Income category"]))
RANGES = {f:(0,1) for f in FEATURES}
RANGES.update(BMI=(1,100),GenHlth=(1,5),MentHlth=(0,30),PhysHlth=(0,30),
Age=(1,13),Education=(1,6),Income=(1,8))
def file_hash(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()

def download(path):
    path=Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".part")
        with urlopen(URL,timeout=90) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response,out)
        tmp.replace(path)
    return path

def load(path):
    raw=pd.read_csv(path)
    required=FEATURES+[TARGET]
    if not set(required).issubset(raw.columns):
        raise ValueError("Dataset schema does not match UCI #891.")
    df=raw[required].apply(pd.to_numeric,errors="coerce")
    valid=df[TARGET].isin([0,1])
    for f,(low,high) in RANGES.items():
        v=df[f]
        valid &= v.between(low,high)&(v.mod(1)==0)
    clean=df.loc[valid].astype(int).reset_index(drop=True)
    if clean[TARGET].nunique()!=2:
        raise ValueError("Both outcome classes are required.")
    audit={"input_rows":len(raw),"retained_rows":len(clean),"excluded_invalid_or_missing":int((~valid).sum()),
           "identical_feature_and_label_rows":int(clean.duplicated().sum()),"sha256":file_hash(path)}
    return clean,audit
