# Teleconsultas SUS-RJ - Predição de Comparecimento (versão final)
# PUC-Rio, IND2622 - Adriana Nascimento, Daniel Araújo, Felipe Abuzed
#
# Base: aba "Base final tratada" (fonte única: nenhuma correção, filtro ou variável nova no código).
# Alvo: Compareceu = 1 (Executado) | Não compareceu = 0 (Faltou + Cancelado pelo Paciente).
# Território: REGIÃO (de residência e de atendimento), em vez da área programática.

import json
import math
import os
import re
import unicodedata
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# Configuração
CAMINHO_PLANILHA = "SaudeDigital_agosto2026_dados_a_serem_trabalhados_v4.xlsx"
PASTA_SAIDA = "resultados_final"
MODELOS_A_RODAR = ["RegressaoLogistica", "RandomForest", "XGBoost"]
PROPORCAO_TREINO = 0.80
SEMENTE = 42
LIMITE_GAP_AUC = 0.10
DIFERENCA_C2_C4 = 0.01
MIN_PERFIL = 30

warnings.filterwarnings("ignore")
os.makedirs(PASTA_SAIDA, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
AZUL, LARANJA, VERDE, CINZA, VERMELHO = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a8a", "#C44E52"
NOME = {"RegressaoLogistica": "Regressão Logística", "RandomForest": "Random Forest", "XGBoost": "XGBoost"}
COR = {"RegressaoLogistica": AZUL, "RandomForest": LARANJA, "XGBoost": VERDE}
br = lambda v, d=3: f"{v:.{d}f}".replace(".", ",")
pct = lambda v: f"{v:.1%}".replace(".", ",")


def norm(s):
    if pd.isna(s):
        return None
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", s).strip()


# Carga e nomes curtos
NOMES = {
    "area_programatica": "ap",
    "Região de atendimento": "regiao_atendimento",
    "sexo": "sexo",
    "raca_cor": "raca_cor",
    "bairro_residencia": "bairro",
    "Região (trazer via tabela de-para área programática ou bairro de residência?)": "regiao_residencia",
    "Renda média por família (nova base para cruzar)": "renda_media",
    "Classe associada": "classe",
    "Faixa salário mínimo": "faixa_sm",
    "profissional_cbo_descricao": "profissional",
    "dthr_marcacao": "dthr_marcacao",
    "estado_marcacao": "estado_marcacao",
    "Nome da doença": "nome_doenca",
    "mes_ano_nascimento": "nascimento",
    "Faixa etária": "faixa_etaria",
}
base = pd.read_excel(CAMINHO_PLANILHA, sheet_name="Base final tratada").rename(columns=NOMES)
renda_tab = pd.read_excel(CAMINHO_PLANILHA, sheet_name="Renda média")
print(f"[2] Base final tratada v4: {len(base)} linhas")

# Alvo
fluxo = [("Base final tratada (entrada)", len(base))]
n_prof = int((base["estado_marcacao"] == "Cancelado pelo Profissional").sum())
ESTADOS = ["Executado", "Faltou", "Cancelado pelo Paciente", "Cancelado pelo Profissional"]
dados = base[base["estado_marcacao"].isin(ESTADOS)].copy()
fluxo.append((f"Base de modelagem ({', '.join(e for e in ESTADOS if e in set(dados['estado_marcacao']))})", len(dados)))
dados["compareceu"] = (dados["estado_marcacao"] == "Executado").astype(int)
composicao = dados["estado_marcacao"].value_counts().rename_axis("estado na base").reset_index(name="agendamentos")
composicao["classe do alvo"] = np.where(composicao["estado na base"] == "Executado", "Compareceu", "Não compareceu")
composicao["% da base"] = composicao["agendamentos"] / len(dados)

sem_regiao = dados.loc[dados["regiao_residencia"].isna(), ["ID", "bairro", "estado_marcacao"]].sort_values("ID")
print(
    f"[3] Região de residência vazia ou com #N/D: {len(sem_regiao)} linhas"
    + (f". IDs: {sem_regiao['ID'].tolist()[:15]} ..." if len(sem_regiao) else " (coluna completa)")
)
print(f"[3] Cancelado pelo Profissional na base: {n_prof}")
NA = "Bairro fora do de-para"
for c in ["regiao_residencia", "classe", "faixa_sm"]:
    dados[c] = dados[c].fillna(NA)
media = dados["compareceu"].mean()
print(
    f"[3] Base de modelagem: {len(dados)} | Compareceu {dados['compareceu'].sum()} ({media:.1%}) | "
    f"Não compareceu {(1 - dados['compareceu']).sum()} ({1 - media:.1%})"
)

# Q1 e Q2: perfil, renda territorial e testes estatísticos
Q1_VARS = {
    "sexo": "Sexo",
    "raca_cor": "Raça/cor",
    "faixa_etaria": "Faixa etária",
    "regiao_residencia": "Região de residência",
    "regiao_atendimento": "Região de atendimento",
}
q1 = []
for v, rot in Q1_VARS.items():
    g = dados.groupby(v)["compareceu"].agg(agendamentos="size", compareceram="sum").reset_index()
    g.insert(0, "variável", rot)
    q1.append(g.rename(columns={v: "categoria"}))
q1 = pd.concat(q1, ignore_index=True)
q1["taxa"] = q1["compareceram"] / q1["agendamentos"]

ORD_CL = ["C2", "C1", "B2", "B1", "A", "Bairro fora do de-para"]
q2c = dados.groupby("classe")["compareceu"].agg(agendamentos="size", compareceram="sum").reindex(ORD_CL).dropna().reset_index()
q2c["renda média do grupo (R$)"] = dados.groupby("classe")["renda_media"].mean().reindex(q2c["classe"]).round(0).values
q2c["taxa"] = q2c["compareceram"] / q2c["agendamentos"]

cr = dados.dropna(subset=["renda_media"]).copy()
cr["quintil"] = pd.qcut(
    cr["renda_media"].rank(method="first"),
    5,
    labels=["1º quintil (20% mais pobres)", "2º quintil", "3º quintil", "4º quintil", "5º quintil (20% mais ricos)"],
)
q2q = cr.groupby("quintil", observed=False)["compareceu"].agg(agendamentos="size", compareceram="sum").reset_index()
q2q["renda média do quintil (R$)"] = cr.groupby("quintil", observed=False)["renda_media"].mean().round(0).values
q2q["taxa"] = q2q["compareceram"] / q2q["agendamentos"]


def erreygers(y, r):
    pos = pd.Series(r).rank(method="average").values / len(r)
    return 8 * np.cov(y, pos, bias=True)[0, 1]


rng = np.random.default_rng(SEMENTE)
yv, rv = cr["compareceu"].values, cr["renda_media"].values
E = erreygers(yv, rv)
ic_E = np.percentile([erreygers(yv[i], rv[i]) for i in (rng.integers(0, len(yv), len(yv)) for _ in range(1000))], [2.5, 97.5])
E_reg = {}
for reg in ["Zona norte", "Zona oeste"]:
    s = cr[cr["regiao_residencia"] == reg]
    E_reg[reg] = erreygers(s["compareceu"].values, s["renda_media"].values)

testes = []
for v, rot in {**Q1_VARS, "classe": "Classe ABEP"}.items():
    ct = pd.crosstab(dados[v], dados["compareceu"])
    chi2, pval, gl, _ = chi2_contingency(ct)
    cramer = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    testes.append({
        "variável": rot,
        "qui-quadrado": round(chi2, 1),
        "graus de liberdade": gl,
        "p-valor": float(f"{pval:.3g}"),
        "V de Cramér": round(cramer, 3),
        "força da associação": "forte" if cramer >= 0.3 else ("moderada" if cramer >= 0.1 else "fraca"),
    })
testes = pd.DataFrame(testes).sort_values("V de Cramér", ascending=False)
print(f"[5] Erreygers {E:.4f} (IC {ic_E[0]:.4f} a {ic_E[1]:.4f})")
print(testes.to_string(index=False))

# Cenários incrementais
CENARIOS = {
    "C1": ["sexo", "raca_cor", "faixa_etaria"],
    "C2": ["sexo", "raca_cor", "faixa_etaria", "regiao_residencia", "classe", "renda_media"],
    "C3": ["sexo", "raca_cor", "faixa_etaria", "regiao_residencia", "classe", "renda_media", "regiao_atendimento"],
    "C4": ["sexo", "raca_cor", "faixa_etaria", "regiao_residencia", "classe", "renda_media", "regiao_atendimento", "bairro"],
}
EXTRAS = {}
TODOS = {**CENARIOS, **EXTRAS}
dados["ap"] = dados["ap"].astype(str)
NUM = ["renda_media"]
JUSTIFICATIVA = pd.DataFrame([
    [
        "C1 - Perfil da pessoa",
        "sexo, raça/cor, faixa etária",
        "Características da própria pessoa (fatores predisponentes do modelo de Andersen). Respondem à Q1.",
        "Renda individual: não existe na base.",
    ],
    [
        "C2 - + Território e renda",
        "C1 + região de residência, classe ABEP, renda média do bairro",
        "Onde a pessoa mora e a condição socioeconômica do bairro (determinantes sociais, Solar & Irwin). Respondem à Q2.",
        "Faixa de salário mínimo: é a mesma informação da classe, com outro nome.",
    ],
    [
        "C3 - + Oferta (Região de atendimento)",
        "C2 + região da unidade de atendimento",
        "Onde o serviço é oferecido (dimensão de oferta, Levesque). Região é mais direta que a AP.",
        "Área programática: o grupo decidiu apresentar o território por região.",
    ],
    [
        "C4 - + Território em escala fina (Bairro)",
        "C3 + bairro de residência",
        "Detalha o território dentro de cada região.",
        "Dia, turno e mês: cada unidade tem horário próprio. Campos preenchidos após a consulta ficam fora.",
    ],
], columns=["conjunto", "variáveis", "por que entram", "o que ficou de fora e por quê"])

# Divisão temporal 80/20
dados = dados.sort_values("dthr_marcacao").reset_index(drop=True)
n_tr = int(len(dados) * PROPORCAO_TREINO)
treino, teste = dados.iloc[:n_tr], dados.iloc[n_tr:]
y_tr, y_te = treino["compareceu"], teste["compareceu"]
CORTE = teste["dthr_marcacao"].min()
print(f"[7] Corte {CORTE:%d/%m/%Y} | treino {len(treino)} ({y_tr.mean():.1%}) | teste {len(teste)} ({y_te.mean():.1%})")


# Pipeline e modelos
def montar(cols, mod, bal, y_ref):
    num = [c for c in cols if c in NUM]
    cat = [c for c in cols if c not in NUM]
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())]), num),
        (
            "cat",
            Pipeline([
                ("imp", SimpleImputer(strategy="constant", fill_value="Sem informação")),
                ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)),
            ]),
            cat,
        ),
    ])
    peso = (y_ref == 0).sum() / (y_ref == 1).sum() if bal else 1
    m = {
        "RegressaoLogistica": LogisticRegression(max_iter=3000, class_weight="balanced" if bal else None),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=SEMENTE, class_weight="balanced" if bal else None
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=SEMENTE,
            scale_pos_weight=peso,
        ),
    }[mod]
    return Pipeline([("prep", prep), ("modelo", m)])


def metr(y, p):
    pred = (p >= 0.5).astype(int)
    return (
        accuracy_score(y, pred),
        recall_score(y, pred, zero_division=0),
        roc_auc_score(y, p),
        average_precision_score(y, p),
    )


# Experimentação (24 rodadas)
linhas, pipes = [], {}
rodadas = [(c, m, b) for c in CENARIOS for m in MODELOS_A_RODAR for b in (False, True)]
rodadas += [(c, m, True) for c in EXTRAS for m in MODELOS_A_RODAR]
for cen, mod, bal in rodadas:
    cols = TODOS[cen]
    p = montar(cols, mod, bal, y_tr).fit(treino[cols], y_tr)
    a1, r1, u1, pr1 = metr(y_tr, p.predict_proba(treino[cols])[:, 1])
    a2, r2, u2, pr2 = metr(y_te, p.predict_proba(teste[cols])[:, 1])
    rid = f"{cen}|{mod}|{'bal' if bal else 'sem'}"
    pipes[rid] = (p, cols)
    linhas.append({
        "conjunto": cen,
        "modelo": NOME[mod],
        "balanceado": "sim" if bal else "não",
        "acurácia treino": a1,
        "acurácia teste": a2,
        "recall treino": r1,
        "recall teste": r2,
        "AUC treino": u1,
        "AUC teste": u2,
        "PR-AUC treino": pr1,
        "PR-AUC teste": pr2,
        "gap AUC": u1 - u2,
        "id": rid,
    })
    print(f"[9] {rid:36s} AUC {u1:.3f} / {u2:.3f} | recall {r2:.3f} | acur {a2:.3f}")

tab = pd.DataFrame(linhas)
tab["elegível"] = np.where(
    tab["conjunto"].isin(CENARIOS) & (tab["balanceado"] == "sim") & (tab["gap AUC"] <= LIMITE_GAP_AUC), "sim", "não"
)
num_cols = [
    "acurácia treino",
    "acurácia teste",
    "recall treino",
    "recall teste",
    "AUC treino",
    "AUC teste",
    "PR-AUC treino",
    "PR-AUC teste",
    "gap AUC",
]
tab[num_cols] = tab[num_cols].round(3)

comp = []
for mod in MODELOS_A_RODAR:
    t = tab[(tab["modelo"] == NOME[mod]) & (tab["elegível"] == "sim")].sort_values("AUC teste", ascending=False)
    b = t.iloc[0]
    c2 = tab[tab["id"] == f"C2|{mod}|bal"].iloc[0]
    c4 = tab[tab["id"] == f"C4|{mod}|bal"].iloc[0]
    comp.append({
        "modelo": NOME[mod],
        "melhor conjunto": b["conjunto"],
        "AUC teste (melhor)": b["AUC teste"],
        "recall teste (melhor)": b["recall teste"],
        "acurácia teste (melhor)": b["acurácia teste"],
        "gap AUC (melhor)": b["gap AUC"],
        "PR-AUC teste (melhor)": b["PR-AUC teste"],
        "AUC teste C2": c2["AUC teste"],
        "AUC teste C4": c4["AUC teste"],
        "C4 - C2": round(c4["AUC teste"] - c2["AUC teste"], 3),
        "id": b["id"],
    })
comp = pd.DataFrame(comp).sort_values("AUC teste (melhor)", ascending=False)
vencedor = comp.iloc[0]
c2s = tab[(tab["conjunto"] == "C2") & (tab["elegível"] == "sim")].sort_values("AUC teste", ascending=False)
melhor_c2 = c2s.iloc[0]
recomendado = (
    melhor_c2["id"] if vencedor["AUC teste (melhor)"] - melhor_c2["AUC teste"] <= DIFERENCA_C2_C4 else vencedor["id"]
)
mod_v = recomendado.split("|")[1]
comp["motivo"] = [
    "Maior AUC no teste entre as rodadas elegíveis"
    if i == 0
    else f"AUC {br(vencedor['AUC teste (melhor)'] - r['AUC teste (melhor)'])} abaixo do vencedor"
    for i, (_, r) in enumerate(comp.iterrows())
]
print(f"[9] Vencedor: {vencedor['id']} | Recomendado: {recomendado}")

# Validação
pipe_r, cols_r = pipes[recomendado]
cen_r, _, _ = recomendado.split("|")
prob = pipe_r.predict_proba(teste[cols_r])[:, 1]
auc_r = roc_auc_score(y_te, prob)
val = [{
    "teste": "1. Linha de base trivial (prever sempre não compareceu)",
    "AUC": 0.5,
    "acurácia": accuracy_score(y_te, np.zeros(len(y_te))),
    "o que prova": "Linha de base que qualquer modelo precisa superar.",
}]
aucs_emb = []
for _ in range(5):
    y_emb = pd.Series(rng.permutation(y_tr.values), index=y_tr.index)
    p_emb = montar(cols_r, mod_v, True, y_emb).fit(treino[cols_r], y_emb).predict_proba(teste[cols_r])[:, 1]
    aucs_emb.append(roc_auc_score(y_te, p_emb))
val.append({
    "teste": "2. Rótulos embaralhados (média de 5 permutações)",
    "AUC": float(np.mean(aucs_emb)),
    "acurácia": np.nan,
    "o que prova": f"Com o alvo sorteado o modelo não acerta (AUC de {br(min(aucs_emb))} a {br(max(aucs_emb))}): o sinal encontrado não é acaso.",
})
bs = []
for _ in range(1000):
    i = rng.integers(0, len(y_te), len(y_te))
    bs.append(roc_auc_score(y_te.iloc[i], prob[i]))
ic_auc = np.percentile(bs, [2.5, 97.5])
val.append({
    "teste": f"3. Modelo selecionado no teste ({NOME[mod_v]} {cen_r})",
    "AUC": auc_r,
    "acurácia": accuracy_score(y_te, (prob >= 0.5).astype(int)),
    "o que prova": f"Intervalo de 95% da AUC: {br(ic_auc[0])} a {br(ic_auc[1])}.",
})
cv = []
for k, (i1, i2) in enumerate(TimeSeriesSplit(n_splits=5).split(dados)):
    a, b = dados.iloc[i1], dados.iloc[i2]
    pp_cv = montar(cols_r, mod_v, True, a["compareceu"]).fit(a[cols_r], a["compareceu"]).predict_proba(b[cols_r])[:, 1]
    cv.append({
        "janela": k + 1,
        "período de teste": f"{b['dthr_marcacao'].min():%m/%Y} a {b['dthr_marcacao'].max():%m/%Y}",
        "taxa real de comparecimento": round(b["compareceu"].mean(), 3),
        "AUC": round(roc_auc_score(b["compareceu"], pp_cv), 3),
    })
cv = pd.DataFrame(cv)
val.append({
    "teste": "4. Validação cruzada temporal (5 janelas)",
    "AUC": cv["AUC"].mean(),
    "acurácia": np.nan,
    "o que prova": f"Funciona em períodos diferentes: AUC de {br(cv['AUC'].min())} a {br(cv['AUC'].max())}.",
})
t_id = tab.set_index("id")
val.append({
    "teste": "5. Modelo restrito ao perfil individual (C1)",
    "AUC": t_id.loc[f"C1|{mod_v}|bal", "AUC teste"],
    "acurácia": t_id.loc[f"C1|{mod_v}|bal", "acurácia teste"],
    "o que prova": "Sexo, raça/cor e idade sozinhos não preveem o comparecimento.",
})
validacao = pd.DataFrame(val)
validacao[["AUC", "acurácia"]] = validacao[["AUC", "acurácia"]].round(3)

cal = pd.DataFrame({"p": prob, "y": y_te.values})
cal["faixa"] = pd.qcut(cal["p"].rank(method="first"), 10, labels=False) + 1
calib = cal.groupby("faixa").agg(
    **{"probabilidade média prevista": ("p", "mean"), "taxa real": ("y", "mean"), "agendamentos": ("y", "size")}
).reset_index().round(3)
print(validacao[["teste", "AUC", "acurácia"]].to_string(index=False))
print(cv.to_string(index=False))

# Importância por permutação e nativa
ROT = {
    "sexo": "Sexo",
    "raca_cor": "Raça/cor",
    "faixa_etaria": "Faixa etária",
    "regiao_residencia": "Região de residência",
    "classe": "Classe ABEP",
    "renda_media": "Renda média do bairro",
    "regiao_atendimento": "Região de atendimento",
    "bairro": "Bairro",
}
perm = []
for mod in MODELOS_A_RODAR:
    p, c = pipes[f"{cen_r}|{mod}|bal"]
    r_imp = permutation_importance(p, teste[c], y_te, scoring="roc_auc", n_repeats=5, random_state=SEMENTE, n_jobs=-1)
    for j, col in enumerate(c):
        perm.append({"modelo": NOME[mod], "variável": ROT[col], "queda na AUC ao embaralhar": round(r_imp.importances_mean[j], 4)})
perm = pd.DataFrame(perm).sort_values(["modelo", "queda na AUC ao embaralhar"], ascending=[True, False])

limpar = lambda n: (
    n.replace("num__", "")
    .replace("cat__", "")
    .replace("infrequent_sklearn", "outros (raros)")
    .replace("regiao_residencia_", "região de residência: ")
    .replace("regiao_atendimento_", "região de atendimento: ")
    .replace("faixa_etaria_", "faixa etária: ")
    .replace("raca_cor_", "raça/cor: ")
    .replace("classe_", "classe ")
    .replace("sexo_", "sexo: ")
    .replace("bairro_", "bairro: ")
    .replace("renda_media", "renda média do bairro")
)
det = []
for mod in MODELOS_A_RODAR:
    p, c = pipes[f"{cen_r}|{mod}|bal"]
    nomes = [limpar(n) for n in p.named_steps["prep"].get_feature_names_out()]
    m = p.named_steps["modelo"]
    if mod == "RegressaoLogistica":
        d = pd.DataFrame({"categoria": nomes, "valor": np.exp(m.coef_[0]), "medida": "razão de chances de COMPARECER"})
        d["ord"] = np.abs(np.log(d["valor"]))
    else:
        d = pd.DataFrame({"categoria": nomes, "valor": m.feature_importances_, "medida": "importância nativa"})
        d["ord"] = d["valor"]
    d.insert(0, "modelo", NOME[mod])
    det.append(d.sort_values("ord", ascending=False).head(15).drop(columns="ord"))
detalhe = pd.concat(det, ignore_index=True).round(4)

# Valores SHAP do modelo recomendado
prep_r, modelo_r = pipe_r.named_steps["prep"], pipe_r.named_steps["modelo"]
X_te_r = prep_r.transform(teste[cols_r])
if mod_v == "RegressaoLogistica":
    explicador = shap.LinearExplainer(modelo_r, prep_r.transform(treino[cols_r]))
else:
    explicador = shap.TreeExplainer(modelo_r)
sv = explicador.shap_values(X_te_r)
sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
ordem_cols = sorted(cols_r, key=len, reverse=True)
var_col = [next(c for c in ordem_cols if n.split("__", 1)[1].startswith(c)) for n in prep_r.get_feature_names_out()]
shap_var = pd.DataFrame(sv, columns=var_col).T.groupby(level=0).sum().T
shap_imp = shap_var.abs().mean().sort_values(ascending=False)
shap_tab = pd.DataFrame({
    "variável": [ROT[c] for c in shap_imp.index],
    "média de |SHAP|": shap_imp.values.round(4),
    "participação": (shap_imp / shap_imp.sum()).values.round(4),
})
shap_regiao = pd.DataFrame()
if "regiao_residencia" in shap_var:
    shap_regiao = (
        shap_var["regiao_residencia"]
        .groupby(teste["regiao_residencia"].values)
        .agg(["mean", "size"])
        .sort_values("mean", ascending=False)
        .reset_index()
    )
    shap_regiao.columns = ["região de residência", "SHAP médio (log-odds)", "agendamentos no teste"]
    shap_regiao = shap_regiao.round(4)
print("[11B] SHAP por variável:")
print(shap_tab.to_string(index=False))

# Perfis combinados e função prever()
dados["chance prevista"] = pipe_r.predict_proba(dados[cols_r])[:, 1]
perfis = (
    dados.groupby(["sexo", "regiao_residencia", "faixa_etaria", "classe"])
    .agg(
        pessoas=("compareceu", "size"),
        **{
            "chance prevista": ("chance prevista", "mean"),
            "taxa real": ("compareceu", "mean"),
            "renda média (R$)": ("renda_media", "mean"),
        },
    )
    .reset_index()
)
perfis = perfis[(perfis["pessoas"] >= MIN_PERFIL) & (perfis["regiao_residencia"] != NA) & (perfis["classe"] != NA)].sort_values(
    "chance prevista", ascending=False
)
perfis["perfil"] = (
    perfis["sexo"].str.replace("Feminino", "Mulher").str.replace("Masculino", "Homem")
    + ", "
    + perfis["regiao_residencia"].str.replace("Zona", "zona")
    + ", "
    + perfis["faixa_etaria"]
    + ", classe "
    + perfis["classe"]
)
perfis["chance"] = np.where(perfis["chance prevista"] >= 0.5, "alta", np.where(perfis["chance prevista"] <= 0.2, "baixa", "média"))
perfis = perfis[["perfil", "pessoas", "chance prevista", "taxa real", "renda média (R$)", "chance"]].round(3)
perfis["renda média (R$)"] = perfis["renda média (R$)"].round(0)

ref_bairro = dados.groupby("bairro")[["regiao_residencia", "classe", "renda_media"]].first()
ref_bairro["bairro"] = ref_bairro.index
ref_bairro.index = ref_bairro.index.map(norm)

# Pós-processamento: calibração, faixas, ganho e agenda exemplo
n_fit = int(len(treino) * 0.8)
tr_fit, tr_cal = treino.iloc[:n_fit], treino.iloc[n_fit:]
mod_80 = montar(cols_r, mod_v, True, tr_fit["compareceu"]).fit(tr_fit[cols_r], tr_fit["compareceu"])
s_cal, s_te = mod_80.predict_proba(tr_cal[cols_r])[:, 1], mod_80.predict_proba(teste[cols_r])[:, 1]
p_iso = IsotonicRegression(out_of_bounds="clip").fit(s_cal, tr_cal["compareceu"]).predict(s_te)
logit = lambda v: np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6))).reshape(-1, 1)
p_platt = LogisticRegression().fit(logit(s_cal), tr_cal["compareceu"]).predict_proba(logit(s_te))[:, 1]
calib_comp = pd.DataFrame([
    {"versão": "Modelo completo (usado)", "AUC": roc_auc_score(y_te, prob), "Brier": brier_score_loss(y_te, prob), "chance média prevista": prob.mean(), "taxa real": y_te.mean()},
    {"versão": "80% do treino + calibração isotônica", "AUC": roc_auc_score(y_te, p_iso), "Brier": brier_score_loss(y_te, p_iso), "chance média prevista": p_iso.mean(), "taxa real": y_te.mean()},
    {"versão": "80% do treino + calibração de Platt", "AUC": roc_auc_score(y_te, p_platt), "Brier": brier_score_loss(y_te, p_platt), "chance média prevista": p_platt.mean(), "taxa real": y_te.mean()},
    {"versão": "Referência: prever a taxa média para todos", "AUC": 0.5, "Brier": brier_score_loss(y_te, np.full(len(y_te), y_tr.mean())), "chance média prevista": y_tr.mean(), "taxa real": y_te.mean()},
]).round(4)
base_prod, iso = pipe_r, None


def chance_comparecer(df):
    return base_prod.predict_proba(df[cols_r])[:, 1]


p_cal = chance_comparecer(teste)
cc = pd.DataFrame({"p": p_cal, "y": y_te.values})
cc["faixa"] = pd.qcut(cc["p"].rank(method="first"), 10, labels=False) + 1
calib_depois = cc.groupby("faixa").agg(
    **{"chance prevista média": ("p", "mean"), "taxa real": ("y", "mean"), "agendamentos": ("y", "size")}
).reset_index().round(3)

modelo_base = base_prod.named_steps["modelo"]
expl_prod = (
    shap.LinearExplainer(modelo_base, base_prod.named_steps["prep"].transform(treino[cols_r]))
    if mod_v == "RegressaoLogistica"
    else shap.TreeExplainer(modelo_base)
)
var_prod = [
    next(c for c in ordem_cols if n.split("__", 1)[1].startswith(c))
    for n in base_prod.named_steps["prep"].get_feature_names_out()
]


def motivos(df, k=2):
    sv_ = expl_prod.shap_values(base_prod.named_steps["prep"].transform(df[cols_r]))
    sv_ = sv_[1] if isinstance(sv_, list) else (sv_[:, :, 1] if np.ndim(sv_) == 3 else sv_)
    agg_ = pd.DataFrame(sv_, columns=var_prod).T.groupby(level=0).sum().T
    textos = []
    for i in range(len(df)):
        linha = agg_.iloc[i]
        partes = []
        for c in linha.abs().sort_values(ascending=False).index[:k]:
            v = df.iloc[i][c]
            valor = f"R$ {v:,.0f}".replace(",", ".") if c == "renda_media" and pd.notna(v) else str(v)
            partes.append(f"{ROT[c]} = {valor} ({'aumenta' if linha[c] > 0 else 'reduz'} a chance)")
        textos.append("; ".join(partes))
    return textos


LIMIARES = {"baixa": 0.20, "alta": 0.50}
ACOES = {
    "Baixa chance": "WhatsApp/SMS e e-mail 72 h e 24 h antes pedindo confirmação; sem resposta, ligação do ACS oferecendo remarcação ou teleconsulta assistida na unidade",
    "Média chance": "WhatsApp/SMS 24 h antes pedindo confirmação, com o link também por e-mail",
    "Alta chance": "Lembrete padrão por WhatsApp/SMS com o link",
}


def faixa_de(p):
    return np.where(p < LIMIARES["baixa"], "Baixa chance", np.where(p < LIMIARES["alta"], "Média chance", "Alta chance"))


def pos_processar(df):
    out = df.copy()
    out["chance de comparecer"] = chance_comparecer(df)
    out["faixa"] = faixa_de(out["chance de comparecer"])
    out["ação sugerida"] = out["faixa"].map(ACOES)
    out["motivo principal"] = motivos(df)
    out["prioridade"] = out["chance de comparecer"].rank(method="first").astype(int)
    return out.sort_values("prioridade")


def resumo_agenda(lista, capacidade=None):
    p = lista["chance de comparecer"].astype(float)
    n = len(lista)
    k = min(n, capacidade if capacidade is not None else int((lista["faixa"] == "Baixa chance").sum()))
    sel = lista.nsmallest(k, "chance de comparecer")
    aus_tot, aus_k = (1 - p).sum(), (1 - sel["chance de comparecer"]).sum()
    return {
        "agendamentos (n)": n,
        "comparecimentos esperados (Σp)": round(p.sum(), 1),
        "ausências esperadas (Σ(1-p))": round(aus_tot, 1),
        "contatos (k)": k,
        "ausências esperadas entre os contatados": round(float(aus_k), 1),
        "precisão esperada dos contatos": round(aus_k / k, 3) if k else None,
        "% das ausências alcançadas": round(aus_k / aus_tot, 3) if aus_tot else None,
        "ganho sobre sorteio": round((aus_k / k) / (aus_tot / n), 2) if k and aus_tot else None,
    }


pp = teste.copy()
pp["chance"] = p_cal
pp["faixa"] = faixa_de(p_cal)
ORD_FX = ["Baixa chance", "Média chance", "Alta chance"]
pos_faixas = pp.groupby("faixa").agg(
    agendamentos=("compareceu", "size"), compareceram=("compareceu", "sum"), **{"chance média prevista": ("chance", "mean")}
).reindex(ORD_FX).reset_index()
pos_faixas["% dos agendamentos"] = pos_faixas["agendamentos"] / len(pp)
pos_faixas["taxa real de comparecimento"] = pos_faixas["compareceram"] / pos_faixas["agendamentos"]
pos_faixas["ação sugerida"] = pos_faixas["faixa"].map(ACOES)
pos_faixas = pos_faixas.round(3)

ordem_pp = pp.sort_values("chance", kind="stable")
total_aus = (1 - pp["compareceu"]).sum()
pos_ganho = []
for f in [0.1, 0.2, 0.3, 0.5]:
    sel = ordem_pp.iloc[: int(len(ordem_pp) * f)]
    pos_ganho.append({
        "agendamentos contatados (os de menor chance)": f,
        "quantidade": len(sel),
        "% deles que de fato não compareceu": round(1 - sel["compareceu"].mean(), 3),
        "% previsto pelo modelo": round(1 - sel["chance"].mean(), 3),
        "% de todas as ausências alcançadas": round((1 - sel["compareceu"]).sum() / total_aus, 3),
        "% de ausências alcançadas por sorteio": f,
    })
pos_ganho = pd.DataFrame(pos_ganho)

pos_regiao = []
for reg, g in pp.groupby("regiao_residencia"):
    auc_dentro = roc_auc_score(g["compareceu"], g["chance"]) if (len(g) >= 100 and g["compareceu"].nunique() == 2) else np.nan
    pos_regiao.append({
        "região de residência": reg,
        "agendamentos no teste": len(g),
        "comparecimentos esperados (Σp)": round(g["chance"].sum(), 0),
        "comparecimentos reais": int(g["compareceu"].sum()),
        "chance prevista média": round(g["chance"].mean(), 3),
        "taxa real": round(g["compareceu"].mean(), 3),
        "AUC dentro da região": None if np.isnan(auc_dentro) else round(auc_dentro, 3),
    })
pos_regiao = pd.DataFrame(pos_regiao).sort_values("taxa real", ascending=False)

dia_demo = teste["dthr_marcacao"].dt.date.value_counts().idxmax()
agenda_dia = teste[teste["dthr_marcacao"].dt.date == dia_demo]
lista_dia = pos_processar(agenda_dia)
resumo_dia = resumo_agenda(lista_dia)
resumo_dia["comparecimentos reais (conferência)"] = int(agenda_dia["compareceu"].sum())
demo = lista_dia[
    ["prioridade", "sexo", "raca_cor", "faixa_etaria", "bairro", "regiao_residencia", "chance de comparecer", "faixa", "ação sugerida", "motivo principal", "compareceu"]
].rename(columns={"raca_cor": "raça/cor", "faixa_etaria": "faixa etária", "regiao_residencia": "região", "compareceu": "compareceu (real)"})
demo["chance de comparecer"] = demo["chance de comparecer"].round(3)

pos_formulas = pd.DataFrame([
    ["Nota do modelo", "s = f(x)", "Probabilidade dada pelo XGBoost para as variáveis x do agendamento."],
    ["Chance de comparecer", "p = s", "A nota do modelo já fica próxima da taxa real (Brier de 0,080); a calibração extra piorou o resultado e não foi aplicada."],
    ["Faixa de prioridade", "Baixa se p < 0,20; Média se 0,20 <= p < 0,50; Alta se p >= 0,50", "Define a ação da equipe para cada agendamento."],
    ["Prioridade", "ordem crescente de p", "Quem tem menor chance é contatado primeiro."],
    ["Comparecimentos esperados", "E[C] = Σ p", "Soma das chances da agenda: quantas pessoas devem comparecer."],
    ["Ausências esperadas", "E[A] = Σ (1 - p)", "Quantas pessoas devem faltar ou cancelar."],
    ["Ausências alcançadas com k contatos", "A_k = Σ (1 - p) nos k agendamentos de menor p", "Quantos faltosos a equipe alcança ligando para k pessoas."],
    ["Precisão dos contatos", "A_k / k", "Parte das ligações que vai, de fato, para quem faltaria."],
    ["Ganho sobre sorteio", "(A_k / k) / (E[A] / n)", "Quantas vezes o modelo supera a escolha aleatória."],
    ["Consultas recuperadas (simulação)", "R = r * A_k", "r é a fração dos contatados que passa a comparecer após a ação (a medir em piloto)."],
], columns=["indicador", "fórmula", "o que significa"])

joblib.dump(
    {
        "base": base_prod,
        "iso": iso,
        "colunas": cols_r,
        "var_prod": var_prod,
        "ref_bairro": ref_bairro,
        "limiares": LIMIARES,
        "acoes": ACOES,
        "rot": ROT,
        "modelo": NOME[mod_v],
        "conjunto": cen_r,
        "na": NA,
        "treinado_ate": f"{treino['dthr_marcacao'].max():%d/%m/%Y}",
    },
    f"{PASTA_SAIDA}/modelo_comparecimento.joblib",
)


def prever(sexo, raca_cor, faixa_etaria, bairro, regiao_atendimento):
    linha = {
        "sexo": sexo,
        "raca_cor": raca_cor,
        "faixa_etaria": faixa_etaria,
        "bairro": bairro,
        "regiao_atendimento": regiao_atendimento,
        "regiao_residencia": NA,
        "classe": NA,
        "renda_media": np.nan,
    }
    if norm(bairro) in ref_bairro.index:
        linha.update(ref_bairro.loc[norm(bairro)].to_dict())
    return float(chance_comparecer(pd.DataFrame([linha]))[0])


exemplos = pd.DataFrame([
    ("Mulher, parda, 59 anos ou mais, mora na Maré, atendida na Zona Norte", prever("Feminino", "Parda", "59 anos ou mais", "Maré", "Zona norte")),
    ("Mulher, parda, 24 a 28 anos, mora na Maré, atendida na Zona Norte", prever("Feminino", "Parda", "24 a 28 anos", "Maré", "Zona norte")),
    ("Homem, branco, 59 anos ou mais, mora no Andaraí, atendido na Zona Norte", prever("Masculino", "Branca", "59 anos ou mais", "Andaraí", "Zona norte")),
    ("Mulher, preta, 29 a 33 anos, mora em Santa Cruz, atendida na Zona Oeste", prever("Feminino", "Preta", "29 a 33 anos", "Santa Cruz", "Zona oeste")),
    ("Homem, pardo, 44 a 48 anos, mora em Campo Grande, atendido na Zona Oeste", prever("Masculino", "Parda", "44 a 48 anos", "Campo Grande", "Zona oeste")),
], columns=["agendamento novo", "chance prevista de comparecer"]).round(3)

# Gráficos PNG (mantidos)
fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
for ax, (v, rot) in zip(axes.flat[:5], Q1_VARS.items()):
    g = q1[(q1["variável"] == rot) & (q1["agendamentos"] >= 30)]
    if v != "faixa_etaria":
        g = g.sort_values("taxa", ascending=False)
    ax.barh(g["categoria"], g["taxa"], color=AZUL)
    for yi, (t, n) in enumerate(zip(g["taxa"], g["agendamentos"])):
        ax.text(t + 0.006, yi, f"{pct(t)} (n={n:,})".replace(",", "."), va="center", fontsize=7.5)
    ax.axvline(media, color=VERMELHO, ls="--", lw=1)
    ax.set_xlim(0, 0.8)
    ax.invert_yaxis()
    ax.set_title(rot, fontsize=10)
    ax.tick_params(axis="y", labelsize=8)
ax = axes.flat[5]
g = q2c[q2c["classe"] != NA]
ax.bar(g["classe"], g["taxa"], color=LARANJA)
for xi, (t, n) in enumerate(zip(g["taxa"], g["agendamentos"])):
    ax.text(xi, t + 0.008, f"{pct(t)}\n(n={int(n):,})".replace(",", "."), ha="center", fontsize=7.5)
ax.axhline(media, color=VERMELHO, ls="--", lw=1)
ax.set_ylim(0, 0.6)
ax.set_title("Classe ABEP do bairro (C2 = mais pobre)", fontsize=10)
fig.suptitle(f"Taxa de comparecimento por grupo (linha vermelha = média geral, {pct(media)})", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/G1_perfil_comparecimento.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
ordem = list(CENARIOS)
for ax, mod in zip(axes, MODELOS_A_RODAR):
    t = tab[(tab["modelo"] == NOME[mod]) & (tab["balanceado"] == "sim")].set_index("conjunto")
    x = np.arange(len(ordem))
    ax.plot(x, t.loc[ordem, "AUC treino"], "--o", color=CINZA, label="Treino")
    ax.plot(x, t.loc[ordem, "AUC teste"], "-s", color=COR[mod], lw=2.3, label="Teste")
    for xi, v in zip(x, t.loc[ordem, "AUC teste"]):
        ax.annotate(br(v), (xi, v), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8)
    ax.axhline(0.5, color=VERMELHO, ls=":", lw=1)
    ax.set_xticks(x, ordem)
    ax.set_title(NOME[mod], fontsize=11)
    ax.set_ylim(0.4, 1.0)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
axes[0].set_ylabel("AUC")
fig.suptitle("Os 3 modelos em cada conjunto (com balanceamento): AUC no treino e no teste", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/G2_modelos_por_conjunto.png", dpi=150)
plt.close()

ordem_v = perm.groupby("variável")["queda na AUC ao embaralhar"].mean().sort_values().index
fig, ax = plt.subplots(figsize=(10, 4.8))
yb = np.arange(len(ordem_v))
h = 0.26
for k, mod in enumerate(MODELOS_A_RODAR):
    s = perm[perm["modelo"] == NOME[mod]].set_index("variável").loc[ordem_v, "queda na AUC ao embaralhar"]
    ax.barh(yb + (k - 1) * h, s.values, h, color=COR[mod], label=NOME[mod])
ax.set_yticks(yb, ordem_v)
ax.set_xlabel("Queda na AUC quando a variável é embaralhada")
ax.legend(fontsize=8, frameon=False, loc="lower right")
ax.set_title(f"Importância por variável - conjunto {cen_r}", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/G3_importancia_por_variavel.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.3, 1, 1]})
ax = axes[0]
v = validacao.dropna(subset=["AUC"]).iloc[::-1]
cores = [VERDE if "selecionado" in s else (VERMELHO if ("embaralhados" in s or "trivial" in s) else CINZA) for s in v["teste"]]
ax.barh(v["teste"], v["AUC"], color=cores)
for yi, a in enumerate(v["AUC"]):
    ax.text(a + 0.005, yi, br(a), va="center", fontsize=8)
ax.axvline(0.5, color=VERMELHO, ls=":", lw=1)
ax.set_xlim(0.3, 1.0)
ax.tick_params(axis="y", labelsize=8)
ax.set_title("(a) Testes de validação (AUC)", fontsize=10)
ax = axes[1]
ax.plot(cv["janela"], cv["AUC"], "-o", color=AZUL, label="AUC")
ax.plot(cv["janela"], cv["taxa real de comparecimento"], "--s", color=CINZA, label="Taxa real de comparecimento")
ax.set_xticks(cv["janela"], [s.replace(" a ", "\na\n") for s in cv["período de teste"]], fontsize=7)
ax.set_ylim(0, 1)
ax.legend(fontsize=8, frameon=False)
ax.set_title("(b) Validação cruzada no tempo", fontsize=10)
ax = axes[2]
ax.plot([0, 1], [0, 1], ":", color=CINZA, label="Calibração perfeita")
ax.plot(calib["probabilidade média prevista"], calib["taxa real"], "-o", color=VERDE, label="Modelo")
ax.set_xlabel("Chance prevista")
ax.set_ylabel("Taxa real")
ax.legend(fontsize=8, frameon=False)
ax.set_title("(c) Calibração: previsto x real (10 faixas)", fontsize=10)
fig.suptitle(f"Validação do modelo selecionado ({NOME[mod_v]}, {cen_r})", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/G4_validacao.png", dpi=150)
plt.close()

top = pd.concat([perfis.head(8), perfis.tail(8)])
fig, ax = plt.subplots(figsize=(11, 6.6))
yy = np.arange(len(top))
ax.scatter(
    top["chance prevista"],
    yy,
    s=60,
    zorder=3,
    label="Chance prevista",
    color=[VERDE if c == "alta" else (VERMELHO if c == "baixa" else CINZA) for c in top["chance"]],
)
ax.scatter(top["taxa real"], yy, marker="|", s=140, color="black", zorder=3, label="Taxa real")
ax.axvline(media, color=CINZA, ls="--", lw=1)
ax.axhline(7.5, color=CINZA, lw=0.6)
ax.set_yticks(yy, [f"{p} (n={n})" for p, n in zip(top["perfil"], top["pessoas"])], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Chance de comparecer")
ax.set_xlim(0, 1)
ax.legend(fontsize=8, frameon=False, loc="lower right")
ax.set_title("Perfis com maior (topo) e menor (base) chance de comparecer", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/G5_perfis.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2 if len(shap_regiao) else 1, figsize=(12, 4.2), squeeze=False)
s6 = shap_tab.iloc[::-1]
ax = axes[0, 0]
ax.barh(s6["variável"], s6["participação"], color="#404040")
for i, v in enumerate(s6["participação"]):
    ax.text(v + 0.005, i, pct(v), va="center", fontsize=9)
ax.set_xlim(0, s6["participação"].max() * 1.2)
ax.set_xlabel("Participação na soma das médias de |SHAP|")
ax.set_title("(a) Contribuição de cada variável", fontsize=11)
if len(shap_regiao):
    ax = axes[0, 1]
    r6 = shap_regiao.iloc[::-1]
    ax.barh(
        r6["região de residência"],
        r6["SHAP médio (log-odds)"],
        color=[VERDE if v > 0 else VERMELHO for v in r6["SHAP médio (log-odds)"]],
    )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("SHAP médio da região (log-odds de comparecer)")
    ax.set_title("(b) Direção do efeito da região de residência", fontsize=11)
fig.suptitle(f"Valores SHAP do modelo selecionado ({NOME[mod_v]}, {cen_r}), conjunto de teste", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/G6_shap.png", dpi=160)
plt.close()

# Exportação da planilha Excel consolidada (8 abas, fonte preta, sem vazamento e sem Q3)
VARIAVEIS = pd.DataFrame([
    ["ID", "Criada pelo grupo", "Descartada", "Identificador da linha."],
    ["area_programatica", "SMS-RJ", "Não usada", "O território foi representado por região."],
    ["Região de atendimento", "Criada pelo grupo", "Modelo (C3)", "Região da unidade, mais direta que a AP."],
    ["sexo", "SMS-RJ", "Modelo (C1)", "Fator predisponente; responde à Q1."],
    ["raca_cor", "SMS-RJ", "Modelo (C1)", "Fator predisponente e de equidade; responde à Q1."],
    ["bairro_residencia", "SMS-RJ", "Modelo (C4)", "Detalha o território."],
    ["Região (residência)", "Criada pelo grupo", "Modelo (C2)", "Território de moradia, divisão oficial da Prefeitura."],
    ["Renda média por família", "Criada pelo grupo", "Modelo (C2)", "Condição socioeconômica do bairro; responde à Q2."],
    ["Classe associada", "Criada pelo grupo", "Modelo (C2)", "Leitura da renda em classes ABEP."],
    ["Faixa salário mínimo", "Criada pelo grupo", "Só descrição", "Repete a classe."],
    ["profissional_cbo_descricao", "SMS-RJ", "Não usada", "Ambiguidade entre profissional agendado e executante."],
    ["tipo_consulta", "SMS-RJ", "Descartada", "Preenchida após a consulta (vazio em 98% das faltas)."],
    ["dthr_marcacao", "SMS-RJ", "Divisão treino/teste", "Ordena os agendamentos no tempo."],
    ["dthr_inicio/fim_atendimento", "SMS-RJ", "Descartada", "Só existe quando a consulta ocorre."],
    ["Mês/Ano da consulta", "Criada pelo grupo", "Descartada", "Indisponível nas faltas e grade própria por unidade."],
    ["estado_marcacao", "SMS-RJ", "Alvo", "Executado = Compareceu; Faltou e Cancelado pelo Paciente = Não compareceu."],
    ["eh_coleta", "SMS-RJ", "Descartada", "Preenchida apenas durante o atendimento."],
    ["condicoes_ativas / Nome da doença", "SMS-RJ / grupo", "Descartada", "Morbidade registrada durante ou após a consulta."],
    ["mes_ano_nascimento", "SMS-RJ", "Não usada", "A faixa etária já representa a idade."],
    ["Faixa etária", "Criada pelo grupo", "Modelo (C1)", "Fator predisponente; responde à Q1."],
], columns=["Coluna da base", "Origem", "Uso no estudo", "Justificativa"])

wb = Workbook()
wb.remove(wb.active)

FONT_NAME = "Calibri"
PRIMARY = "2F5597"
F_TITLE = Font(name=FONT_NAME, size=14, bold=True, color=PRIMARY)
F_SUB = Font(name=FONT_NAME, size=10, italic=True, color="595959")
F_SEC = Font(name=FONT_NAME, size=11, bold=True, color=PRIMARY)
F_HDR = Font(name=FONT_NAME, size=11, bold=True, color="FFFFFF")
F_BODY = Font(name=FONT_NAME, size=11, bold=False, color="000000")
F_BOLD = Font(name=FONT_NAME, size=11, bold=True, color="000000")

FILL_HDR = PatternFill(start_color=PRIMARY, end_color=PRIMARY, fill_type="solid")
FILL_SEC = PatternFill(start_color="E9EFF7", end_color="E9EFF7", fill_type="solid")
FILL_ALT = PatternFill(fill_type=None)
FILL_TOT = PatternFill(start_color="EDF2F8", end_color="EDF2F8", fill_type="solid")

THIN_SIDE = Side(style="thin", color="D9D9D9")
MED_DARK = Side(style="medium", color=PRIMARY)
DOUBLE_DARK = Side(style="double", color=PRIMARY)

BORDER_DATA = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)
BORDER_HDR = Border(left=THIN_SIDE, right=THIN_SIDE, top=MED_DARK, bottom=MED_DARK)
BORDER_TOT = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=DOUBLE_DARK)

AL_LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)
AL_RIGHT = Alignment(horizontal="right", vertical="center")
AL_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)


def setup_sheet(title, freeze_cell="A4"):
    ws = wb.create_sheet(title=title)
    ws.views.sheetView[0].showGridLines = True
    ws.page_setup.orientation = "landscape"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    if freeze_cell:
        ws.freeze_panes = freeze_cell
    return ws


def write_banner(ws, title_text, subtitle_text, last_col):
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=last_col)
    ws.cell(1, 1, title_text).font = F_TITLE
    ws.cell(1, 1).alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[1].height = 26
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=last_col)
    ws.cell(2, 1, subtitle_text).font = F_SUB
    ws.cell(2, 1).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[2].height = 22


def write_sec(ws, row, text, last_col):
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=last_col)
    for col in range(1, last_col + 1):
        ws.cell(row, col).fill = FILL_SEC
        ws.cell(row, col).border = Border(bottom=Side(style="thin", color=PRIMARY))
    ws.cell(row, 1, text).font = F_SEC
    ws.cell(row, 1).alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[row].height = 22
    return row + 1


def to_py(v):
    if isinstance(v, (np.floating, float)) and np.isnan(v):
        return None
    if isinstance(v, np.generic):
        return v.item()
    return v


def write_tbl(ws, start_row, headers, rows, col_formats=None, col_aligns=None, zebra=False, total_row_idx=None):
    col_formats = col_formats or {}
    col_aligns = col_aligns or {}
    r = start_row
    for idx, h in enumerate(headers):
        c = ws.cell(r, idx + 1, h)
        c.font = F_HDR
        c.fill = FILL_HDR
        c.border = BORDER_HDR
        c.alignment = col_aligns.get(idx, AL_LEFT)
    ws.row_dimensions[r].height = 24
    r += 1
    for i, row_data in enumerate(rows):
        is_tot = total_row_idx is not None and i == total_row_idx
        for idx, raw_v in enumerate(row_data):
            v = to_py(raw_v)
            c = ws.cell(r, idx + 1, v)
            c.font = F_BOLD if is_tot else F_BODY
            c.border = BORDER_TOT if is_tot else BORDER_DATA
            if is_tot:
                c.fill = FILL_TOT
            elif zebra and i % 2 == 1:
                c.fill = FILL_ALT
            if idx in col_aligns:
                c.alignment = col_aligns[idx]
            elif isinstance(v, (int, float)) or (isinstance(v, str) and v.startswith("=")):
                c.alignment = AL_RIGHT
            else:
                c.alignment = AL_LEFT
            if idx in col_formats and col_formats[idx]:
                c.number_format = col_formats[idx]
        r += 1
    return r


def set_widths_and_heights(ws, widths):
    for col_letter, w in widths.items():
        ws.column_dimensions[col_letter].width = w
    merged_widths = {}
    for rng in ws.merged_cells.ranges:
        if rng.min_row == rng.max_row:
            total_w = sum((ws.column_dimensions[get_column_letter(c)].width or 12) for c in range(rng.min_col, rng.max_col + 1))
            merged_widths[(rng.min_row, rng.min_col)] = total_w
    for r in range(3, ws.max_row + 1):
        max_lines = 1
        is_hdr = False
        for c in range(1, ws.max_column + 1):
            cell = ws.cell(r, c)
            val = cell.value
            if val is None:
                continue
            if cell.fill and cell.fill.start_color and cell.fill.start_color.rgb == f"00{PRIMARY}":
                is_hdr = True
            s = str(val)
            if s.startswith("="):
                continue
            eff_w = merged_widths.get((r, c), ws.column_dimensions[get_column_letter(c)].width or 14)
            usable = max(eff_w - 3, 8)
            lines = sum(max(1, math.ceil(len(p) / usable)) for p in s.split("\n"))
            max_lines = max(max_lines, lines)
        ws.row_dimensions[r].height = max(24 if is_hdr else 20, max_lines * 15 + 7)


# Aba 1: Resumo
ws1 = setup_sheet("Resumo", "A4")
write_banner(
    ws1,
    "Predição de Comparecimento a Teleconsultas na APS do Rio de Janeiro",
    f"Base final tratada (SMS-RJ) | {len(dados):,} agendamentos válidos | Questões Q1 e Q2".replace(",", "."),
    4,
)

# Aba 2: Dados e Variáveis (sem Detector de vazamento)
ws2 = setup_sheet("Dados e Variáveis", "A4")
write_banner(
    ws2,
    "Dados da Amostra e Seleção de Variáveis",
    f"Consolidação da amostra final ({len(dados):,} agendamentos), distribuição do alvo e uso das colunas da base".replace(",", "."),
    4,
)
r = write_sec(ws2, 4, "1. Fluxo da amostra e distribuição do desfecho", 4)
r = write_tbl(ws2, r, ["Etapa", "Agendamentos"], fluxo, col_formats={1: "#,##0"})
r += 2
dist_start = r + 1
dist_end = dist_start + len(composicao) - 1
dist_tot = dist_end + 1
dist_rows = [
    [row["estado na base"], int(row["agendamentos"]), row["classe do alvo"], f"=B{dist_start + i}/$B${dist_tot}"]
    for i, (_, row) in enumerate(composicao.iterrows())
]
dist_rows.append(["Total", f"=SUM(B{dist_start}:B{dist_end})", "", f"=SUM(D{dist_start}:D{dist_end})"])
exec_row = dist_start + list(composicao["estado na base"]).index("Executado")
r = write_tbl(
    ws2, r, ["Estado na base", "Agendamentos", "Classe do alvo", "% da base"], dist_rows,
    col_formats={1: "#,##0", 3: "0.0%"}, total_row_idx=len(dist_rows) - 1
)
r += 2
r = write_sec(ws2, r, "2. Dicionário e decisão de uso das variáveis da base", 4)
r = write_tbl(ws2, r, list(VARIAVEIS.columns), VARIAVEIS.values.tolist(), zebra=False)
set_widths_and_heights(ws2, {"A": 36, "B": 20, "C": 22, "D": 62})

# Aba 3: Q1 e Q2 - Perfil e Renda
ws3 = setup_sheet("Q1 e Q2 - Perfil e Renda", "A4")
write_banner(
    ws3,
    "Q1 e Q2: Perfil de Comparecimento, Renda Territorial e Testes Estatísticos",
    "Taxas calculadas por fórmula (compareceram / agendamentos), índice de Erreygers e qui-quadrado",
    6,
)
r = write_sec(ws3, 4, "1. Taxa de comparecimento por perfil individual e território (Q1)", 5)
q1_start = r + 1
q1_rows = [[row["variável"], row["categoria"], int(row["agendamentos"]), int(row["compareceram"]), f"=D{q1_start+i}/C{q1_start+i}"] for i, (_, row) in enumerate(q1.iterrows())]
r = write_tbl(ws3, r, ["Variável", "Categoria", "Agendamentos", "Compareceram", "Taxa de comparecimento"], q1_rows, col_formats={2: "#,##0", 3: "#,##0", 4: "0.0%"}, zebra=False)
reg_idx = [q1_start + i for i, (_, row) in enumerate(q1.iterrows()) if row["variável"] == "Região de residência"]

r += 2
r = write_sec(ws3, r, "2. Comparecimento por classe ABEP e quintis de renda do bairro (Q2)", 5)
cls_start = r + 1
cls_rows = [[row["classe"], int(row["agendamentos"]), int(row["compareceram"]), float(row["renda média do grupo (R$)"]), f"=C{cls_start+i}/B{cls_start+i}"] for i, (_, row) in enumerate(q2c.iterrows())]
r = write_tbl(ws3, r, ["Classe ABEP", "Agendamentos", "Compareceram", "Renda média do grupo (R$)", "Taxa de comparecimento"], cls_rows, col_formats={1: "#,##0", 2: "#,##0", 3: "R$ #,##0", 4: "0.0%"})

r += 2
q_start = r + 1
q_rows = [[str(row["quintil"]), int(row["agendamentos"]), int(row["compareceram"]), float(row["renda média do quintil (R$)"]), f"=C{q_start+i}/B{q_start+i}"] for i, (_, row) in enumerate(q2q.iterrows())]
r = write_tbl(ws3, r, ["Quintil de renda do bairro", "Agendamentos", "Compareceram", "Renda média do quintil (R$)", "Taxa de comparecimento"], q_rows, col_formats={1: "#,##0", 2: "#,##0", 3: "R$ #,##0", 4: "0.0%"})

r += 2
r = write_sec(ws3, r, "3. Índice de concentração de Erreygers (gradiente por renda)", 5)
err_rows = [
    ["Índice de Erreygers (base toda)", round(float(E), 4)],
    ["IC 95% - inferior", round(float(ic_E[0]), 4)],
    ["IC 95% - superior", round(float(ic_E[1]), 4)],
    ["Erreygers só na Zona Norte", round(float(E_reg["Zona norte"]), 4)],
    ["Erreygers só na Zona Oeste", round(float(E_reg["Zona oeste"]), 4)],
]
r = write_tbl(ws3, r, ["Métrica", "Valor"], err_rows, col_formats={1: "0.0000"})

r += 2
r = write_sec(ws3, r, "4. Testes de associação bivariada (qui-quadrado e V de Cramér)", 6)
r = write_tbl(
    ws3, r,
    ["Variável", "Qui-quadrado", "Graus de liberdade", "p-valor", "V de Cramér", "Força"],
    testes.values.tolist(),
    col_formats={1: "#,##0.0", 2: "#,##0", 3: "0.00E+00", 4: "0.000"},
    col_aligns={5: AL_CENTER},
)

set_widths_and_heights(ws3, {"A": 28, "B": 22, "C": 16, "D": 24, "E": 22, "F": 14})

# Aba 4: Modelos e Validação
ws4 = setup_sheet("Modelos e Validação", "A4")
write_banner(
    ws4,
    "Modelagem Preditiva, Experimentos (C1 a C4) e Validação",
    "Blocos incrementais de variáveis, 24 rodadas treino/teste, comparação dos algoritmos e validação temporal",
    12,
)
r = write_sec(ws4, 4, "1. Grupos de experimentação (C1 a C4)", 12)
t1_hdr = r
r = write_tbl(ws4, r, ["Grupo de experimentação", "Variáveis incluídas", "Justificativa conceitual", "Exclusões e motivo"], JUSTIFICATIVA.values.tolist())
for rr in range(t1_hdr, r):
    v4 = ws4.cell(rr, 4).value
    ws4.cell(rr, 4).value = None
    ws4.merge_cells(start_row=rr, start_column=3, end_row=rr, end_column=7)
    ws4.cell(rr, 8, v4)
    ws4.cell(rr, 8).font = F_HDR if rr == t1_hdr else F_BODY
    ws4.cell(rr, 8).alignment = AL_LEFT
    ws4.merge_cells(start_row=rr, start_column=8, end_row=rr, end_column=12)
    for cc in range(3, 13):
        ws4.cell(rr, cc).border = BORDER_HDR if rr == t1_hdr else BORDER_DATA
        if rr == t1_hdr:
            ws4.cell(rr, cc).fill = FILL_HDR

r += 2
r = write_sec(ws4, r, "2. Resultados das 24 rodadas experimentais (divisão temporal 80/20)", 12)
exp_start = r + 1
exp_rows = []
rec_exp_row = exp_start
for i, (_, row) in enumerate(tab.iterrows()):
    rr = exp_start + i
    if row["id"] == recomendado:
        rec_exp_row = rr
    exp_rows.append([
        row["cenário"], row["modelo"], row["balanceado"],
        row["acurácia treino"], row["acurácia teste"], row["recall treino"], row["recall teste"],
        row["AUC treino"], row["AUC teste"], row["PR-AUC treino"], row["PR-AUC teste"],
        f"=H{rr}-I{rr}",
    ])
r = write_tbl(
    ws4, r,
    ["Grupo de experimentação", "Modelo", "Balanceado", "Acurácia treino", "Acurácia teste", "Recall treino", "Recall teste", "AUC treino", "AUC teste", "PR-AUC treino", "PR-AUC teste", "Gap AUC"],
    exp_rows,
    col_formats={3: "0.0%", 4: "0.0%", 5: "0.0%", 6: "0.0%", 7: "0.000", 8: "0.000", 9: "0.000", 10: "0.000", 11: "0.000"},
    col_aligns={0: AL_CENTER, 2: AL_CENTER},
    zebra=False,
)

r += 2
r = write_sec(ws4, r, "3. Comparação das melhores rodadas elegíveis por algoritmo", 12)
comp_start = r + 1
comp_rows = [
    [
        row["modelo"], row["melhor cenário"], row["AUC teste (melhor)"], row["recall teste (melhor)"],
        row["acurácia teste (melhor)"], row["gap AUC (melhor)"], row["PR-AUC teste (melhor)"],
        row["AUC teste C2"], row["AUC teste C4"], f"=I{comp_start+i}-H{comp_start+i}", row["motivo"],
    ]
    for i, (_, row) in enumerate(comp.iterrows())
]
r = write_tbl(
    ws4, r,
    ["Modelo", "Melhor grupo de experimentação", "AUC teste", "Recall teste", "Acurácia teste", "Gap AUC", "PR-AUC teste", "AUC teste C2", "AUC teste C4", "C4 - C2", "Observação"],
    comp_rows,
    col_formats={2: "0.000", 3: "0.0%", 4: "0.0%", 5: "0.000", 6: "0.000", 7: "0.000", 8: "0.000", 9: "0.000"},
    col_aligns={1: AL_CENTER},
)

r += 2
r = write_sec(ws4, r, "4. Testes de sanidade e validação do modelo selecionado", 12)
t4_hdr = r
r = write_tbl(ws4, r, ["Teste de validação", "AUC", "Acurácia", "Interpretação"], validacao.values.tolist(), col_formats={1: "0.000", 2: "0.0%"})
for rr in range(t4_hdr, r):
    ws4.merge_cells(start_row=rr, start_column=4, end_row=rr, end_column=12)
    for cc in range(4, 13):
        ws4.cell(rr, cc).border = BORDER_HDR if rr == t4_hdr else BORDER_DATA
        if rr == t4_hdr:
            ws4.cell(rr, cc).fill = FILL_HDR

r += 2
r = write_sec(ws4, r, "5. Validação cruzada temporal em 5 janelas (TimeSeriesSplit)", 12)
r = write_tbl(ws4, r, ["Janela", "Período de teste", "Taxa real de comparecimento", "AUC"], cv.values.tolist(), col_formats={0: "0", 2: "0.0%", 3: "0.000"}, col_aligns={0: AL_CENTER, 1: AL_CENTER})

set_widths_and_heights(ws4, {"A": 30, "B": 24, "C": 14, "D": 15, "E": 15, "F": 14, "G": 14, "H": 13, "I": 13, "J": 14, "K": 30, "L": 12})

# Aba 5: Importância e SHAP
ws5 = setup_sheet("Importância e SHAP", "A4")
write_banner(
    ws5,
    "Interpretabilidade: Permutação, Valores SHAP e Peso por Categoria (Q2)",
    "Queda de AUC por permutação nos 3 modelos, decomposição SHAP e detalhamento por categoria",
    4,
)
r = write_sec(ws5, 4, f"1. Importância por permutação no conjunto {cen_r} (queda média na AUC)", 4)
r = write_tbl(ws5, r, ["Modelo", "Variável", "Queda na AUC ao embaralhar"], perm.values.tolist(), col_formats={2: "0.0000"}, zebra=False)

r += 2
r = write_sec(ws5, r, f"2. Contribuição SHAP global por variável ({NOME[mod_v]} {cen_r}, teste)", 4)
shap_start = r + 1
shap_end = shap_start + len(shap_tab) - 1
shap_tot = shap_end + 1
shap_rows = [[row["variável"], float(row["média de |SHAP|"]), f"=B{shap_start+i}/$B${shap_tot}"] for i, (_, row) in enumerate(shap_tab.iterrows())]
shap_rows.append(["Total", f"=SUM(B{shap_start}:B{shap_end})", f"=SUM(C{shap_start}:C{shap_end})"])
r = write_tbl(ws5, r, ["Variável", "Média de |SHAP|", "Participação (%)"], shap_rows, col_formats={1: "0.0000", 2: "0.0%"}, total_row_idx=len(shap_rows) - 1)

terr_shap_cells = [
    f"'Importância e SHAP'!C{shap_start + i}"
    for i, (_, row) in enumerate(shap_tab.iterrows())
    if row["variável"] in ("Renda média do bairro", "Região de residência", "Classe ABEP")
]


if len(shap_regiao):
    r += 2
    r = write_sec(ws5, r, "3. Direção média do efeito SHAP por região de residência (log-odds)", 4)
    r = write_tbl(ws5, r, ["Região de residência", "SHAP médio (log-odds)", "Agendamentos no teste"], shap_regiao.values.tolist(), col_formats={1: "0.000", 2: "#,##0"})

r += 2
r = write_sec(ws5, r, "4. Importância detalhada por categoria (Razão de chances e importância nativa)", 4)
r = write_tbl(ws5, r, ["Modelo", "Categoria", "Valor", "Medida"], detalhe.values.tolist(), col_formats={2: "0.0000"}, zebra=False)
set_widths_and_heights(ws5, {"A": 26, "B": 34, "C": 20, "D": 30})

# Aba 6: Perfis e Exemplos
ws6 = setup_sheet("Perfis e Exemplos", "A4")
write_banner(
    ws6,
    "Perfis Combinados de Risco e Exemplos de Previsão",
    f"Combinações de sexo, região, faixa etária e classe ABEP com n >= {MIN_PERFIL} e simulações de novos agendamentos",
    6,
)
r = write_sec(ws6, 4, "1. Exemplos de previsão para novos agendamentos", 6)
r = write_tbl(ws6, r, ["Perfil do agendamento simulado", "Chance prevista de comparecer"], exemplos.values.tolist(), col_formats={1: "0.0%"})
r += 2
r = write_sec(ws6, r, f"2. Perfis combinados ordenados por chance prevista (n >= {MIN_PERFIL})", 6)
r = write_tbl(
    ws6, r,
    ["Perfil combinado", "Agendamentos", "Chance prevista", "Taxa real", "Renda média (R$)", "Faixa"],
    perfis.values.tolist(),
    col_formats={1: "#,##0", 2: "0.0%", 3: "0.0%", 4: "R$ #,##0"},
    col_aligns={5: AL_CENTER},
    zebra=False,
)
set_widths_and_heights(ws6, {"A": 44, "B": 16, "C": 18, "D": 14, "E": 18, "F": 14})

# Aba 7: Pós-Processamento
ws7 = setup_sheet("Pós-Processamento", "A4")
write_banner(
    ws7,
    "Pós-Processamento: Regras Operacionais, Calibração, Faixas e Ganho",
    "Tradução das probabilidades em priorização de contatos, avaliação de calibração (Brier) e leitura territorial",
    7,
)
r = write_sec(ws7, 4, "1. Fórmulas operacionais do módulo de pós-processamento", 7)
r = write_tbl(ws7, r, ["Indicador", "Fórmula", "Significado operacional"], pos_formulas.values.tolist())

r += 2
r = write_sec(ws7, r, f"2. Desempenho das faixas de prioridade no teste (n = {len(teste):,})".replace(",", "."), 7)
pfa_start = r + 1
pfa_end = pfa_start + len(pos_faixas) - 1
pfa_tot = pfa_end + 1
pfa_rows = [
    [row["faixa"], int(row["agendamentos"]), int(row["compareceram"]), float(row["chance média prevista"]), f"=B{pfa_start+i}/$B${pfa_tot}", f"=C{pfa_start+i}/B{pfa_start+i}", row["ação sugerida"]]
    for i, (_, row) in enumerate(pos_faixas.iterrows())
]
pfa_rows.append(["Total", f"=SUM(B{pfa_start}:B{pfa_end})", f"=SUM(C{pfa_start}:C{pfa_end})", "", f"=SUM(E{pfa_start}:E{pfa_end})", f"=C{pfa_tot}/B{pfa_tot}", ""])
r = write_tbl(ws7, r, ["Faixa", "Agendamentos", "Compareceram", "Chance média prevista", "% dos agendamentos", "Taxa real", "Ação recomendada"], pfa_rows, col_formats={1: "#,##0", 2: "#,##0", 3: "0.0%", 4: "0.0%", 5: "0.0%"}, total_row_idx=len(pfa_rows) - 1)

r += 2
r = write_sec(ws7, r, "3. Ganho cumulativo ao priorizar contatos de menor chance", 7)
r = write_tbl(ws7, r, ["% da agenda contatada", "Agendamentos", "% real de ausência", "% previsto pelo modelo", "% das ausências alcançadas", "% por sorteio"], pos_ganho.values.tolist(), col_formats={0: "0%", 1: "#,##0", 2: "0.0%", 3: "0.0%", 4: "0.0%", 5: "0%"})

r += 2
r = write_sec(ws7, r, "4. Comparação de calibração e desempenho por decil no teste", 7)
r = write_tbl(ws7, r, ["Versão do modelo", "AUC", "Escore de Brier", "Chance média prevista", "Taxa real"], calib_comp.values.tolist(), col_formats={1: "0.000", 2: "0.000", 3: "0.0%", 4: "0.0%"})
r += 2
r = write_tbl(ws7, r, ["Decil", "Chance prevista média", "Taxa real", "Agendamentos"], calib_depois.values.tolist(), col_formats={0: "0", 1: "0.0%", 2: "0.0%", 3: "#,##0"}, col_aligns={0: AL_CENTER})

r += 2
r = write_sec(ws7, r, "5. Leitura territorial no conjunto de teste", 7)
pr_start = r + 1
pr_end = pr_start + len(pos_regiao) - 1
pr_tot = pr_end + 1
pr_rows = [
    [row["região de residência"], int(row["agendamentos no teste"]), float(row["comparecimentos esperados (Σp)"]), int(row["comparecimentos reais"]), float(row["chance prevista média"]), f"=D{pr_start+i}/B{pr_start+i}", row["AUC dentro da região"]]
    for i, (_, row) in enumerate(pos_regiao.iterrows())
]
pr_rows.append(["Total", f"=SUM(B{pr_start}:B{pr_end})", f"=SUM(C{pr_start}:C{pr_end})", f"=SUM(D{pr_start}:D{pr_end})", "", f"=D{pr_tot}/B{pr_tot}", ""])
r = write_tbl(ws7, r, ["Região de residência", "Agendamentos", "Comparecimentos esperados", "Comparecimentos reais", "Chance média prevista", "Taxa real", "AUC intrarregional"], pr_rows, col_formats={1: "#,##0", 2: "#,##0", 3: "#,##0", 4: "0.0%", 5: "0.0%", 6: "0.000"}, total_row_idx=len(pr_rows) - 1)
set_widths_and_heights(ws7, {"A": 28, "B": 18, "C": 22, "D": 22, "E": 20, "F": 16, "G": 44})

# Aba 8: Agenda Exemplo
ws8 = setup_sheet("Agenda Exemplo", "A9")
write_banner(
    ws8,
    f"Exemplo de Lista de Prioridade Diária (Agenda de {dia_demo:%d/%m/%Y})",
    f"Ordenação crescente de chance prevista para {len(demo)} agendamentos reais do conjunto de teste",
    11,
)
ag_start = 9
ag_end = ag_start + len(demo) - 1
write_tbl(
    ws8, 3,
    ["Resumo da agenda", "Valor", "Indicador operacional", "Quantidade"],
    [
        ["Comparecimentos esperados (soma p)", f"=SUM(G{ag_start}:G{ag_end})", "Total de agendamentos na agenda", f"=COUNTA(A{ag_start}:A{ag_end})"],
        ["Comparecimentos reais observados", f"=SUM(K{ag_start}:K{ag_end})", "Agendamentos na faixa baixa (< 20%)", f'=COUNTIF(H{ag_start}:H{ag_end},"Baixa chance")'],
    ],
    col_formats={1: "0.0", 3: "#,##0"},
)
ws8["B5"].number_format = "#,##0"
write_tbl(
    ws8, 8,
    ["Prioridade", "Sexo", "Raça/cor", "Faixa etária", "Bairro", "Região", "Chance prevista", "Faixa", "Ação sugerida", "Motivo principal (SHAP)", "Compareceu (real)"],
    demo.values.tolist(),
    col_formats={0: "0", 6: "0.0%", 10: "0"},
    col_aligns={0: AL_CENTER, 7: AL_CENTER, 10: AL_CENTER},
    zebra=False,
)
set_widths_and_heights(ws8, {"A": 12, "B": 12, "C": 12, "D": 16, "E": 22, "F": 16, "G": 16, "H": 15, "I": 44, "J": 44, "K": 16})

# Preencher Aba 1 (Resumo) com referências vivas às demais abas
r = write_sec(ws1, 4, "1. Indicadores principais do estudo", 4)
kpis_resumo = [
    ["Total de agendamentos válidos", f"='Dados e Variáveis'!B{dist_tot}", "Base final tratada (sem cancelamentos pelo profissional)", "Dados e Variáveis"],
    ["Atendimentos executados (compareceram)", f"='Dados e Variáveis'!B{exec_row}", "Classe positiva do alvo (y = 1)", "Dados e Variáveis"],
    ["Taxa geral de comparecimento", f"='Dados e Variáveis'!D{exec_row}", "Proporção de agendamentos executados", "Dados e Variáveis"],
    ["Modelo selecionado (parcimônia)", f"{NOME[mod_v]} ({cen_r}, balanceado)", "Variáveis individuais + região, classe ABEP e renda do bairro", "Modelos e Validação"],
    [f"AUC no conjunto de teste ({NOME[mod_v]} {cen_r})", f"='Modelos e Validação'!I{rec_exp_row}", f"PR-AUC de {br(t_id.loc[recomendado, 'PR-AUC teste'])} e acurácia de {pct(t_id.loc[recomendado, 'acurácia teste'])} no teste", "Modelos e Validação"],
    ["Participação territorial no SHAP", f"=SUM({','.join(terr_shap_cells)})", "Soma de Renda média, Região de residência e Classe ABEP", "Importância e SHAP"],
    [f"Comparecimentos esperados ({dia_demo:%d/%m/%Y})", "='Agenda Exemplo'!B4", f"{br(resumo_dia['comparecimentos esperados (Σp)'], 1)} esperados frente a {resumo_dia['comparecimentos reais (conferência)']} observados em {len(demo)} agendamentos", "Agenda Exemplo"],
]
r = write_tbl(ws1, r, ["Indicador", "Valor", "Observação", "Aba de referência"], kpis_resumo, col_aligns={0: AL_LEFT, 1: AL_RIGHT, 2: AL_LEFT, 3: AL_LEFT})
ws1["B5"].alignment = AL_LEFT
ws1["B6"].number_format = "#,##0"
ws1["B7"].number_format = "#,##0"
ws1["B8"].number_format = "0.0%"
ws1["B9"].alignment = AL_LEFT
ws1["B10"].number_format = "0.000"
ws1["B11"].number_format = "0.0%"
ws1["B12"].number_format = "0.0"

r += 2
r = write_sec(ws1, r, "2. Estrutura das abas consolidadas", 4)
write_tbl(
    ws1, r,
    ["Aba", "Conteúdo consolidado", "Etapa", "Escopo"],
    [
        ["Dados e Variáveis", "Fluxo da amostra, distribuição do desfecho e dicionário de variáveis", "Método", "2 tabelas"],
        ["Q1 e Q2 - Perfil e Renda", "Taxas de comparecimento por perfil, classe ABEP, quintis de renda, Erreygers e qui-quadrado", "Q1 e Q2", "4 tabelas"],
        ["Modelos e Validação", "Grupos de experimentação C1 a C4, 24 experimentos treino/teste, comparação final e validação temporal", "Modelagem", "4 tabelas"],
        ["Importância e SHAP", "Importância por permutação (3 modelos), decomposição SHAP e importância por categoria", "Q2", "4 tabelas"],
        ["Perfis e Exemplos", f"Combinações de perfil (n >= {MIN_PERFIL}) ordenadas por chance e exemplos de previsão", "Q2 / Aplicação", "2 tabelas"],
        ["Pós-Processamento", "Fórmulas operacionais, teste de calibração, faixas de prioridade, ganho e leitura regional", "Apoio à decisão", "6 tabelas"],
        ["Agenda Exemplo", f"Lista diária priorizada gerada para a agenda real de {dia_demo:%d/%m/%Y} ({len(demo)} agendamentos)", "Apoio à decisão", f"{len(demo)} registros"],
    ],
    col_aligns={0: AL_LEFT, 1: AL_LEFT, 2: AL_CENTER, 3: AL_CENTER},
)
set_widths_and_heights(ws1, {"A": 38, "B": 48, "C": 50, "D": 22})

excel_saida = f"{PASTA_SAIDA}/resultados_comparecimento_consolidado.xlsx"
wb.save(excel_saida)

# Exportação auxiliar em JSON e pickle
res = {
    "n": len(dados),
    "media": media,
    "corte": f"{CORTE:%d/%m/%Y}",
    "n_tr": len(treino),
    "n_te": len(teste),
    "tx_tr": y_tr.mean(),
    "tx_te": y_te.mean(),
    "E": E,
    "ic_E": list(ic_E),
    "E_reg": E_reg,
    "vencedor": vencedor["id"],
    "recomendado": recomendado,
    "auc_vencedor": float(vencedor["AUC teste (melhor)"]),
    "auc_melhor_c2": float(melhor_c2["AUC teste"]),
    "auc_r": auc_r,
    "ic_auc": list(ic_auc),
    "fluxo": fluxo,
    "n_prof": n_prof,
    "n_sem_regiao": len(sem_regiao),
    "sem_regiao_bairros": sem_regiao["bairro"].value_counts().head(6).to_dict(),
    "n_comp": int(dados["compareceu"].sum()),
    "n_nao": int((1 - dados["compareceu"]).sum()),
    "pr_auc_r": float(t_id.loc[recomendado, "PR-AUC teste"]),
    "dia_demo": f"{dia_demo:%d/%m/%Y}",
    "resumo_dia": resumo_dia,
}
with open(f"{PASTA_SAIDA}/resumo.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, default=float, indent=1)
for nome_pkl, df_pkl in [
    ("tab", tab), ("comp", comp), ("val", validacao), ("cv", cv), ("perm", perm), ("det", detalhe),
    ("perfis", perfis), ("ex", exemplos), ("q1", q1), ("q2c", q2c), ("q2q", q2q), ("testes", testes),
    ("comp_alvo", composicao), ("shap_tab", shap_tab), ("shap_regiao", shap_regiao), ("pos_faixas", pos_faixas),
    ("pos_ganho", pos_ganho), ("pos_regiao", pos_regiao), ("calib_comp", calib_comp),
    ("calib_depois", calib_depois), ("demo", demo), ("pos_formulas", pos_formulas), ("calib", calib),
]:
    df_pkl.to_pickle(f"{PASTA_SAIDA}/{nome_pkl}.pkl")
print(f"[14] Planilha consolidada e gráficos salvos em '{PASTA_SAIDA}/'")

# Resumo no terminal
L = "=" * 78
print(f"\n{L}\nRESULTADOS DO ESTUDO - PREDIÇÃO DE COMPARECIMENTO ÀS TELECONSULTAS DO SUS-RJ\n{L}")
mil = lambda v: f"{int(v):,}".replace(",", ".")
print(
    f"Base: {mil(len(dados))} agendamentos | Compareceu {mil(dados['compareceu'].sum())} ({pct(media)}) | "
    f"Não compareceu {mil((1 - dados['compareceu']).sum())} ({pct(1 - media)})"
)
print("\nQ1 - Taxa de comparecimento por região de residência:")
for _, row in q1[q1["variável"] == "Região de residência"].sort_values("taxa", ascending=False).iterrows():
    print(f"   {row['categoria']:<22} {pct(row['taxa']):>7}   ({int(row['compareceram'])} / {int(row['agendamentos'])})")
print("\nQ1 - Associação com o comparecimento (qui-quadrado, V de Cramér):")
for _, row in testes.iterrows():
    print(f"   {row['variável']:<24} V = {br(row['V de Cramér'])}  ({row['força da associação']})")
print(f"\nQ2 - Índice de Erreygers (renda do bairro): {br(E, 4)} (IC 95%: {br(ic_E[0], 4)} a {br(ic_E[1], 4)})")
print(f"     Dentro da Zona Norte: {br(E_reg['Zona norte'], 4)} | dentro da Zona Oeste: {br(E_reg['Zona oeste'], 4)}")
print("\nQ2 - Melhor rodada de cada modelo (teste):")
for _, row in comp.iterrows():
    print(
        f"   {row['modelo']:<20} {row['melhor cenário']}  AUC {br(row['AUC teste (melhor)'])} | "
        f"recall {pct(row['recall teste (melhor)'])} | acurácia {pct(row['acurácia teste (melhor)'])} | "
        f"AUC no C2 {br(row['AUC teste C2'])}"
    )
rl = t_id.loc[recomendado]
print(
    f"\nModelo selecionado: {NOME[mod_v]} no {cen_r} - AUC {br(rl['AUC teste'])} (IC 95%: {br(ic_auc[0])} a {br(ic_auc[1])}), "
    f"acurácia {pct(rl['acurácia teste'])}, recall {pct(rl['recall teste'])}, PR-AUC {br(rl['PR-AUC teste'])} "
    f"(linha de base {br(y_te.mean())})"
)
print("\nValidação:")
for _, row in validacao.iterrows():
    print(f"   {row['teste']:<52} AUC {br(row['AUC'])}")
print("\nQ2 - Importância por variável (queda média na AUC, 3 modelos):")
for v_name, q_val in perm.groupby("variável")["queda na AUC ao embaralhar"].mean().sort_values(ascending=False).items():
    print(f"   {v_name:<24} {br(q_val)}")
print(f"\nQ2 - Valores SHAP do modelo selecionado ({NOME[mod_v]}, {cen_r}):")
for _, row in shap_tab.iterrows():
    print(f"   {row['variável']:<24} {pct(row['participação'])}")
print(
    f"\nCalibração: Brier do modelo usado {br(calib_comp.iloc[0]['Brier'])}; com calibração isotônica {br(calib_comp.iloc[1]['Brier'])}; "
    f"referência (taxa média) {br(calib_comp.iloc[3]['Brier'])}"
)
print("\nUso do modelo - faixas de prioridade (teste):")
for _, row in pos_faixas.iterrows():
    print(f"   {row['faixa']:<28} {pct(row['% dos agendamentos'])} dos agendamentos | comparecimento real {pct(row['taxa real de comparecimento'])}")
g30 = pos_ganho[pos_ganho.iloc[:, 0] == 0.3].iloc[0]
print(f"   Contatar os 30% de menor chance alcança {pct(g30['% de todas as ausências alcançadas'])} das ausências (sorteio: 30,0%)")
print("\nPerfis com MAIOR chance de comparecer:")
for _, row in perfis.head(5).iterrows():
    print(f"   {row['perfil']:<55} {pct(row['chance prevista'])} (real {pct(row['taxa real'])}, n={row['pessoas']})")
print("Perfis com MENOR chance de comparecer:")
for _, row in perfis.tail(5).iterrows():
    print(f"   {row['perfil']:<55} {pct(row['chance prevista'])} (real {pct(row['taxa real'])}, n={row['pessoas']})")
print(L)