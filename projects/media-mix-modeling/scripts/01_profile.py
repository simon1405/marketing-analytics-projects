"""Profile the public Meridian geo_media sample before modelling."""
import sys
import pandas as pd

CSV = sys.argv[1]
df = pd.read_csv(CSV)
df["time"] = pd.to_datetime(df["time"])

print("shape:", df.shape)
print("geos:", df["geo"].nunique(), sorted(df["geo"].unique()))
print("weeks:", df["time"].nunique(), df["time"].min().date(), "->", df["time"].max().date())
step = df["time"].sort_values().drop_duplicates().diff().dropna().value_counts()
print("time step:", dict(step))
print("balanced panel:", len(df) == df["geo"].nunique() * df["time"].nunique())
print("\ncolumns:")
for c in df.columns:
    print(f"  {c:42s} {str(df[c].dtype):10s} nulls={df[c].isna().sum()}")

media = [c for c in df.columns if c.endswith("_impression")]
spend = [c for c in df.columns if c.endswith("_spend")]
ctrl = [c for c in df.columns if c.endswith("_control")]
print("\nmedia:", media)
print("spend:", spend)
print("controls:", ctrl)

print("\n--- totals over full period ---")
tot_spend = df[spend].sum()
print("total spend:        %15.0f" % tot_spend.sum())
for c in spend:
    print(f"  {c:22s} {tot_spend[c]:15,.0f}  ({tot_spend[c]/tot_spend.sum():6.1%})")
print("total conversions:  %15.0f" % df["conversions"].sum())
print("overall cost/conv:  %15.4f" % (tot_spend.sum() / df["conversions"].sum()))

print("\n--- per-impression cost (CPM-ish) ---")
for m, s in zip(media, spend):
    print(f"  {m:24s} spend/impr = {df[s].sum()/df[m].sum():.6f}")

print("\n--- population ---")
pop = df.groupby("geo")["population"].first()
print(pop.to_string())
print("pop share max/min: %.2f" % (pop.max() / pop.min()))

print("\n--- conversions by geo (share) ---")
g = df.groupby("geo")["conversions"].sum()
print((g / g.sum()).round(4).to_string())

print("\n--- controls summary ---")
print(df[ctrl + ["revenue_per_conversion"]].describe().T.to_string())

print("\n--- yearly spend / conversions ---")
df["year"] = df["time"].dt.year
print(df.groupby("year").agg(
    weeks=("time", "nunique"),
    spend=(spend[0], "sum"),
    conversions=("conversions", "sum"),
).to_string())
yr = df.groupby("year")[spend].sum()
yr["total"] = yr.sum(axis=1)
print(yr.to_string())
