"""跨境电商综试区 DID → 企业 ESG：基准回归 + 8 组异质性分析 + 组间差异检验 + 异方差检验。
y = 华证 ESG 综合得分（0-100），did = 综试区获批×政策后（归并口径）。
样本 year>=2009（华证 2009 年起评级）。双向固定效应：公司内去均值 + 年份哑变量，
标准误按公司聚类。输出 JSON 供报告生成。
复现：python3 did_esg_异质性分析.py
"""
import json
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from scipy import stats

ESG_CSV = "/Users/qiyue/WorkBuddy/WWWWOK/output/合并数据_控制变量与ESG/合并数据_控制变量_华证ESG.csv"
POL_CSV = "/Users/qiyue/WorkBuddy/WWWWOK/output/高管数字化背景与跨境电商综试区/公司面板_含政策虚拟变量.csv"
OUT = "/Users/qiyue/WorkBuddy/WWWWOK/output/跨境电商综试区与ESG"

Y = "ESG综合得分"
CONTROLS = ["Size", "Lev", "ROA", "Growth", "Cashflow", "Top1", "Dual",
            "Indep", "Board", "ListAge", "Mshare", "Mfee", "Big4"]
EAST = {"辽宁省", "北京市", "天津市", "河北省", "上海市", "江苏省", "浙江省",
        "福建省", "山东省", "广东省", "海南省"}
POLLUTED = {"B06", "B07", "B08", "B09", "B10", "C15", "C17", "C19", "C22",
            "C25", "C26", "C27", "C28", "C29", "C30", "C31", "C32", "C33",
            "C44", "C45"}

# ---------- 数据 ----------
esg = pd.read_csv(ESG_CSV, encoding="utf-8-sig", low_memory=False,
                  usecols=["stkcd", "year", Y, "省份", "行业代码", "Pay", "FIXED"] + CONTROLS)
pol = pd.read_csv(POL_CSV, encoding="utf-8-sig", usecols=["stkcd", "year", "did"])
df = esg.merge(pol, on=["stkcd", "year"], how="left")
df = df[df.year >= 2009].copy()
df[Y] = pd.to_numeric(df[Y], errors="coerce")
for c in CONTROLS:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["省份"] = df["省份"].astype(str).str.strip()
df["行业代码"] = df["行业代码"].astype(str).str.strip()
df["east"] = df["省份"].isin(EAST).astype(int)
df["pollute"] = df["行业代码"].isin(POLLUTED).astype(int)
df["pay_hi"] = (df["Pay"] > df.groupby("year")["Pay"].transform("median")).astype(int)
df["fix_hi"] = (df["FIXED"] > df.groupby("year")["FIXED"].transform("median")).astype(int)

need = [Y, "did"] + CONTROLS
df = df.dropna(subset=need)
print(f"回归样本: {len(df):,} 行, {df.stkcd.nunique():,} 家公司, {df.year.min()}-{df.year.max()}")


# ---------- 回归 ----------
def did_reg(sub):
    """did 对 y 的双向 FE 回归（within + 年份哑变量），聚类稳健 SE。"""
    cols = ["did"] + CONTROLS
    g = sub.groupby("stkcd")[cols + [Y]]
    dm = g.transform("mean")
    y = sub[Y] - dm[Y]
    X = sub[cols] - dm[cols]
    yd = pd.get_dummies(sub["year"], prefix="y", drop_first=True, dtype=float)
    tmp = pd.concat([sub[["stkcd"]], yd], axis=1)
    yd_dm = yd - tmp.groupby("stkcd")[list(yd.columns)].transform("mean")
    X = pd.concat([X, yd_dm], axis=1)
    ok = y.notna() & X.notna().all(axis=1)
    Xo = sm.add_constant(X[ok])
    res = sm.OLS(y[ok], Xo).fit(cov_type="cluster",
                                cov_kwds={"groups": sub.loc[ok, "stkcd"]}, use_t=True)
    return {"b": float(res.params["did"]), "se": float(res.bse["did"]),
            "p": float(res.pvalues["did"]), "n": int(ok.sum()),
            "r2": float(res.rsquared), "resid": res.resid, "exog": Xo}


def star(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def ztest(r1, r2, lab):
    """组间系数差异 z 检验（两组独立样本近似）。"""
    z = (r1["b"] - r2["b"]) / np.sqrt(r1["se"] ** 2 + r2["se"] ** 2)
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    print(f"   组间差异 [{lab}]: z={z:.3f}, p={p:.4f} {'***' if p<0.01 else '**' if p<0.05 else '*' if p<0.1 else ''}")
    return {"label": lab, "z": round(z, 3), "p": round(p, 4)}


# ---------- 基准 ----------
base = did_reg(df)
print(f"基准: did={base['b']:.4f}{star(base['p'])} (se={base['se']:.4f}), n={base['n']:,}, R2={base['r2']:.4f}")
bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(base["resid"], base["exog"])
print(f"Breusch-Pagan 异方差检验: LM={bp_lm:.1f}, p={bp_lm_p:.4g}  "
      f"{'→ 存在异方差（已用聚类稳健标准误）' if bp_lm_p < 0.05 else '→ 未拒绝同方差'}")

# ---------- 8 组异质性 ----------
groups = [
    ("(1) 高人力资本(Pay高)", df.pay_hi == 1), ("(2) 低人力资本(Pay低)", df.pay_hi == 0),
    ("(3) 东部沿海", df.east == 1), ("(4) 中西部内陆", df.east == 0),
    ("(5) 重污染行业", df.pollute == 1), ("(6) 非重污染行业", df.pollute == 0),
    ("(7) 资本密集型(FIXED高)", df.fix_hi == 1), ("(8) 劳动密集型(FIXED低)", df.fix_hi == 0),
]
rows, ztests = [], []
for name, mask in groups:
    r = did_reg(df[mask])
    c, se = f"{r['b']:.4f}{star(r['p'])}", f"({r['se']:.4f})"
    rows.append({"组": name, "系数": c, "标准误": se, "样本量": r["n"], "R2": round(r["r2"], 4)})
    print(f"   {name}: did={c} {se}  n={r['n']:,}  R2={r['r2']:.4f}")

print("组间差异检验（费舍尔式 z 检验，独立样本近似）：")
pairs = [(0, 1, "人力资本高低"), (2, 3, "东部vs中西部"), (4, 5, "重污染vs非重污染"), (6, 7, "资本vs劳动密集")]
for i, j, lab in pairs:
    ztests.append(ztest(did_reg(df[groups[i][1]]), did_reg(df[groups[j][1]]), lab))

# ---------- 输出 ----------
os.makedirs(OUT, exist_ok=True)
summary = {
    "sample": {"n": int(base["n"]), "firms": int(df.stkcd.nunique()),
               "years": f"{df.year.min()}-{df.year.max()}",
               "did_share": round((df.did == 1).mean() * 100, 2)},
    "base": {k: base[k] for k in ("b", "se", "p", "n", "r2")},
    "het": [{"group": r["组"], "coef": r["系数"], "se": r["标准误"],
             "n": r["样本量"], "r2": r["R2"]} for r in rows],
    "ztests": ztests,
    "bp_test": {"lm": round(float(bp_lm), 1), "p": float(bp_lm_p)},
    "grouping_note": ("分组变量均为面板真实可得列构造：Pay(高管薪酬)与 FIXED(固定资产占比) "
                      "按逐年中位数分组；东部沿海=辽京津冀沪苏浙闽鲁粤琼；重污染行业按证监会代码"
                      "(B06-B10,C15-C33,C44,C45)。参考文献的「高管海外经历/人力资本」需高管个人"
                      "数据，本面板无该字段，分别以企业区域与薪酬代理替代。"),
}
with open(f"{OUT}/did_esg_结果.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
pd.DataFrame(rows).to_csv(f"{OUT}/异质性回归表.csv", index=False, encoding="utf-8-sig")
print("已输出 did_esg_结果.json 与 异质性回归表.csv")
