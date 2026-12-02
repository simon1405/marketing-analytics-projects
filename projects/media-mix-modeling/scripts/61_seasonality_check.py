"""Is the Q4 drop the holdout model missed a recurring seasonal pattern?"""
import pandas as pd

df = pd.read_csv("data/geo_media.csv", usecols=["time", "conversions",
                                                "Channel0_spend", "Channel1_spend",
                                                "Channel2_spend", "Channel3_spend"])
df["time"] = pd.to_datetime(df["time"])
SP = [c for c in df.columns if c.endswith("_spend")]
nat = df.groupby("time").agg(conv=("conversions", "sum"),
                             spend=(SP[0], "sum")).reset_index()
nat["spend"] = df.groupby("time")[SP].sum().sum(axis=1).values
nat["year"] = nat["time"].dt.year
nat["week"] = nat["time"].dt.isocalendar().week.astype(int)

print("=== national conversions, weeks 43-52 by year (the holdout window's weeks) ===")
late = nat[nat["week"] >= 43]
piv = late.pivot_table(index="week", columns="year", values="conv", aggfunc="first")
print((piv / 1e6).round(1).to_string())

print("\n=== mean weekly conversions, weeks 43-52 vs weeks 1-42, by year ===")
for y in [2021, 2022, 2023]:
    a = nat[(nat.year == y) & (nat.week >= 43)]["conv"].mean()
    b = nat[(nat.year == y) & (nat.week < 43)]["conv"].mean()
    if pd.notna(a) and pd.notna(b):
        print(f"  {y}: late {a/1e6:7.1f}M  early {b/1e6:7.1f}M  ratio {a/b:5.3f}")

print("\n=== actual holdout window (2023-10-23 .. 2024-01-15) vs same calendar weeks earlier ===")
hw = nat[(nat.time >= "2023-10-23") & (nat.time <= "2024-01-15")]
print(f"  2023/24 holdout window mean: {hw['conv'].mean()/1e6:.1f}M over {len(hw)} weeks")
for y, (a, b) in {2021: ("2021-10-25", "2022-01-17"), 2022: ("2022-10-24", "2023-01-16")}.items():
    w = nat[(nat.time >= a) & (nat.time <= b)]
    print(f"  {y}/{str(y+1)[2:]} same weeks   mean: {w['conv'].mean()/1e6:.1f}M over {len(w)} weeks")

print("\n=== was spend also lower in the holdout window? ===")
print(f"  holdout window mean weekly spend: ${hw['spend'].mean()/1e6:.2f}M")
rest = nat[nat.time < "2023-10-23"]
print(f"  training window mean weekly spend: ${rest['spend'].mean()/1e6:.2f}M")
print(f"  ratio: {hw['spend'].mean()/rest['spend'].mean():.3f}")

print("\n=== full-series trend: mean conversions per year ===")
print((nat.groupby("year")["conv"].agg(["mean", "count"]) / [1e6, 1]).round(1).to_string())
