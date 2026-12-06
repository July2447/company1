"""跨境电商综试区 DID → 企业 ESG：基准回归 + did×SOE 调节效应（交互项）。
调节变量 SOE（是否国企）：① 不在控制变量里；② 不随时间变化（公司内恒定）。
含企业固定效应的 within 模型里，SOE 本身被 FE 吸收，其调节作用通过 did×SOE 交互项识别。
y = 华证 ESG 综合得分（0-100），did = 综试区获批×政策后。
样本 year>=2009。双向固定效应：公司内去均值 + 年份哑变量，标准误按公司聚类。
复现：python3 did_esg_调节效应_SOE.py
"""
import json
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm

ESG_CSV = "/Users/qiyue/WorkBuddy/WWWWOK/output/合并数据_控制变量与ESG/合并数据_控制变量_华证ESG.csv"
POL_CSV = "/Users/qiyue/WorkBuddy/WWWWOK/output/高管数字化背景与跨境电商综试区/公司面板_含政策虚拟变量.csv"
OUT = "/Users/qiyue/WorkBuddy/WWWWOK/output/跨境电商综试区与ESG"

Y = "ESG综合得分"
CONTROLS = ["Size", "Lev", "ROA", "Growth", "Cashflow", "Top1", "Dual",
            "Indep", "Board", "ListAge", "Mshare", "Mfee", "Big4"]
MODERATOR = "SOE"  # 是否国企，不随时间变化，非控制变量

# ---------- 数据 ----------
esg = pd.read_csv(ESG_CSV, encoding="utf-8-sig", low_memory=False,
                  usecols=["stkcd", "year", Y, MODERATOR] + CONTROLS)
pol = pd.read_csv(POL_CSV, encoding="utf-8-sig", usecols=["stkcd", "year", "did"])
df = esg.merge(pol, on=["stkcd", "year"], how="left")
df = df[df.year >= 2009].copy()
df[Y] = pd.to_numeric(df[Y], errors="coerce")
for c in CONTROLS:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df[MODERATOR] = pd.to_numeric(df[MODERATOR], errors="coerce")

# did × SOE 交互项
df["did_x_soe"] = df["did"] * df[MODERATOR]

need = [Y, "did", MODERATOR, "did_x_soe"] + CONTROLS
df = df.dropna(subset=need)
print(f"回归样本: {len(df):,} 行, {df.stkcd.nunique():,} 家公司, {df.year.min()}-{df.year.max()}")
print(f"SOE 分布: 国企={(df[MODERATOR]==1).sum():,}  非国企={(df[MODERATOR]==0).sum():,}")
# 校验 SOE 是否真的不随时间变化（公司内恒定）
const_rate = (df.groupby("stkcd")[MODERATOR].nunique() <= 1).mean()
print(f"SOE 公司内恒定占比: {const_rate*100:.1f}%")


def within_fit(sub, terms):
    """对指定交互项做 within(公司去均值)+年份哑变量 的双向 FE 回归，聚类稳健 SE。"""
    cols = terms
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
    return res, int(ok.sum())


def grab(res, key):
    return {"b": float(res.params[key]), "se": float(res.bse[key]),
            "p": float(res.pvalues[key])}


def star(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


# ---------- 模型 1：基准 DID（无交互） ----------
base_terms = ["did"] + CONTROLS
res1, n1 = within_fit(df, base_terms)
b1 = grab(res1, "did")
print(f"\n[模型1 基准] did={b1['b']:.4f}{star(b1['p'])} (se={b1['se']:.4f}), n={n1:,}, R2={res1.rsquared:.4f}")

# ---------- 模型 2：基准 + did×SOE 交互 ----------
inter_terms = ["did", "did_x_soe"] + CONTROLS
res2, n2 = within_fit(df, inter_terms)
bd = grab(res2, "did")          # SOE=0 组的 DID 效应
bi = grab(res2, "did_x_soe")    # 交互项：国企相对非国企的额外效应
print(f"[模型2 交互] did={bd['b']:.4f}{star(bd['p'])} (se={bd['se']:.4f}), "
      f"did×SOE={bi['b']:.4f}{star(bi['p'])} (se={bi['se']:.4f}), n={n2:,}, R2={res2.rsquared:.4f}")

# 国企组的边际效应 = did + did×SOE（因 SOE 取 0/1）
# 用 delta 方法精确计算：协方差来自聚类 vcov
b_soe = bd["b"] + bi["b"]
vcov2 = res2.cov_params()
# within 后列名丢失，改用参数顺序：const 在首位，did 在其后，did_x_soe 再其后
names = list(res2.params.index)
i_did = names.index("did")
i_int = names.index("did_x_soe")
var_soe = vcov2.iloc[i_did, i_did] + vcov2.iloc[i_int, i_int] + 2 * vcov2.iloc[i_did, i_int]
se_soe = float(np.sqrt(var_soe))
z_soe = b_soe / se_soe
from scipy import stats
p_soe = 2 * (1 - stats.norm.cdf(abs(z_soe)))
print(f"   [边际效应] 国企组 DID = {b_soe:.4f}{star(p_soe)} (se={se_soe:.4f}, z={z_soe:.3f}, p={p_soe:.4f})")

# ---------- 输出 ----------
os.makedirs(OUT, exist_ok=True)
summary = {
    "sample": {"n": n2, "firms": int(df.stkcd.nunique()),
               "years": f"{df.year.min()}-{df.year.max()}",
               "soe_n": int((df[MODERATOR] == 1).sum()),
               "nonsoe_n": int((df[MODERATOR] == 0).sum()),
               "soe_time_invariant": round(const_rate * 100, 2)},
    "moderator": {"name": MODERATOR, "note": "是否国企；不在控制变量中，且公司内不随时间变化"},
    "model1_base": {"did": b1, "n": n1, "r2": round(float(res1.rsquared), 4)},
    "model2_interaction": {
        "did": bd, "did_x_soe": bi, "n": n2, "r2": round(float(res2.rsquared), 4),
        "soe_marginal_effect": {"b": round(b_soe, 4), "se": round(se_soe, 4),
                                "z": round(z_soe, 3), "p": round(p_soe, 4)},
    },
    "controls": CONTROLS,
}
with open(f"{OUT}/did_esg_调节_SOE_结果.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

# 人类可读汇总
print("\n" + "=" * 60)
print("结果汇总")
print(f"基准 DID (无交互):            {b1['b']:.4f}{star(b1['p'])}  (se={b1['se']:.4f})")
print(f"基准 DID (含交互, SOE=0组):   {bd['b']:.4f}{star(bd['p'])}  (se={bd['se']:.4f})")
print(f"交互项 did×SOE:               {bi['b']:.4f}{star(bi['p'])}  (se={bi['se']:.4f})")
print(f"国企组边际效应 (did+did×SOE):  {b_soe:.4f}{star(p_soe)}  (se={se_soe:.4f})")
print("=" * 60)
print("已输出 did_esg_调节_SOE_结果.json")
