import json
import os
import time

import altair as alt
import pandas as pd
import streamlit as st

from cracklab import algorithms, experiments
from interface import widgets

st.title("Experimentos")
st.write(
    "Executa o benchmark do `legacy/crack.py` em um processo separado, com o paralelismo "
    "original. Cada imagem processada vira um vetor de pixels classificado por 1-NN em "
    "validação cruzada 2-fold."
)
st.info(
    "Todas as métricas desta página são de **classificação de imagens** (Positive vs. "
    "Negative). Elas não medem a qualidade da segmentação por pixel: o dataset não tem "
    "máscaras de referência.", icon="ℹ️")

ALL = list(algorithms.METHODS)
YAX = alt.Axis(labelLimit=220)

# ---------------------------------------------------------------------------
# Nova execução
# ---------------------------------------------------------------------------
active = experiments.active_run()

with st.expander("Nova execução", expanded=active is None and not experiments.list_runs()):
    data_dir = st.text_input("Pasta do dataset (com Positive/ e Negative/)", "./dataset",
                             help="Caminho relativo à pasta do CrackLab ou absoluto.")
    v = experiments.validate_dataset(data_dir)
    if v["ok"]:
        msg = (f"{v['counts']['Positive']} imagens Positive, "
               f"{v['counts']['Negative']} Negative — {v['path']}")
        if v["synthetic"]:
            st.warning("Dataset SINTÉTICO (contém SYNTHETIC.txt). " + msg)
        else:
            st.success(msg)
    else:
        st.error(v["message"])

    max_n = min(v["counts"].values()) if v.get("counts") else 1
    c1, c2, c3 = st.columns(3)
    n_per_class = c1.number_input("Imagens por classe", 1, max(1, max_n),
                                  min(100, max(1, max_n)),
                                  help="O sorteio é feito uma vez, com a semente do sorteio.")
    repeats = c2.number_input("Repetições (2-fold)", 1, 50, 3,
                              help="Cada repetição usa outra partição dos folds; a amostra "
                                   "de imagens é a mesma.")
    size = c3.number_input("Tamanho do vetor (size×size)", 8, 256, 64,
                           help="A saída é redimensionada para size×size e achatada.")
    c4, c5, c6 = st.columns(3)
    workers = c4.number_input("Workers (processos)", 1, os.cpu_count() or 1,
                              max(1, (os.cpu_count() or 2) - 1))
    seed = c5.number_input("Semente do sorteio e dos folds", 0, 2**31 - 1, 0)
    gc_on = c6.checkbox("Semente do GrabCut", value=True,
                        help="cv2.setRNGSeed antes de cada imagem. Torna o GrabCut "
                             "reproduzível e independente do número de workers. No CLI, o "
                             "padrão é desativado.")
    gc_seed = c6.number_input("Valor", 0, 2**31 - 1, 0, disabled=not gc_on,
                              label_visibility="collapsed") if gc_on else None

    run_all = st.checkbox("Todos os métodos (all)", value=False)
    methods = ALL if run_all else st.multiselect(
        "Métodos", ALL, default=algorithms.DEFAULT_METHODS, format_func=widgets.preset_label)
    debug_pcrm = st.checkbox("Salvar etapas do PCRM (--debug-pcrm)", value=False)
    note = st.text_input("Anotação (opcional)", "",
                         help="Fica gravada no config.json da execução.")

    if any(m.startswith("grabcut") for m in methods) and n_per_class >= 500:
        st.caption("O GrabCut é lento: com milhares de imagens, cada variante pode levar "
                   "vários minutos.")

    start = st.button("Iniciar execução", type="primary",
                      disabled=(active is not None) or not v["ok"] or not methods)
    if active is not None:
        st.caption("Já existe uma execução em andamento; aguarde ou cancele.")
    if start:
        try:
            rid = experiments.start_run({
                "data": data_dir, "methods": list(methods), "n_per_class": int(n_per_class),
                "size": int(size), "repeats": int(repeats), "workers": int(workers),
                "seed": int(seed), "gc_seed": None if gc_seed is None else int(gc_seed),
                "debug_pcrm": debug_pcrm, "note": note})
            st.session_state["exp_selected"] = rid
            time.sleep(0.5)
            st.rerun()
        except Exception as e:
            st.error(f"Não foi possível iniciar: {e}")


# ---------------------------------------------------------------------------
# Acompanhamento
# ---------------------------------------------------------------------------
@st.fragment(run_every=1.0)
def monitor():
    run = experiments.active_run()
    if run is None:
        if st.session_state.get("exp_was_running"):
            st.session_state["exp_was_running"] = False
            st.rerun()               # atualiza o histórico ao terminar
        return
    st.session_state["exp_was_running"] = True
    st.session_state["exp_selected"] = run["run_id"]
    st.subheader(f"Em execução: {run['run_id']}")
    nd, nt = len(run["methods_done"]), run["total_methods"]
    frac = nd / nt if nt else 0
    if run["current_total"]:
        frac += (run["current_done"] / run["current_total"]) / nt
    st.progress(min(frac, 1.0),
                text=f"Métodos concluídos: {nd}/{nt}"
                     + (f" — {run['current_method']}: {run['current_done']}/"
                        f"{run['current_total']} imagens" if run["current_method"] else ""))
    if run["elapsed_s"] is not None:
        st.caption(f"Tempo decorrido: {run['elapsed_s']:.0f} s")
    if run["stop_requested"]:
        st.warning("Cancelamento solicitado: a execução para ao terminar o método atual.")
    elif st.button("Cancelar após o método atual"):
        experiments.request_stop(run["run_id"])
        st.rerun(scope="fragment")
    with st.expander("Log"):
        st.code(experiments.log_tail(run["run_id"]) or "(vazio)", language=None)


monitor()

# ---------------------------------------------------------------------------
# Histórico e resultados
# ---------------------------------------------------------------------------
st.divider()
st.subheader("Execuções")
runs = [r for r in experiments.list_runs() if r["state"] != "em execução"]
if not runs:
    st.caption("Nenhuma execução registrada ainda.")
    st.stop()


def run_label(r):
    c = r["config"]
    tag = "  [SINTÉTICO]" if c["dataset"]["synthetic"] else ""
    return (f"{r['run_id']} — {r['state']} — {c['params']['n_per_class']}/classe, "
            f"{len(c['params']['methods'])} métodos{tag}")


ids = [r["run_id"] for r in runs]
sel = st.session_state.get("exp_selected")
idx = ids.index(sel) if sel in ids else 0
run = st.selectbox("Execução", runs, index=idx, format_func=run_label)
cfg = run["config"]
res = experiments.load_results(run["run_id"])

if cfg["dataset"]["synthetic"]:
    st.warning("Esta execução usou dados SINTÉTICOS. Os números servem apenas para testar a "
               "ferramenta e não devem ser usados no relatório.")
if run["state"] == "cancelada":
    st.warning(f"Execução cancelada; métodos concluídos: {', '.join(run['methods_done']) or 'nenhum'}.")
elif run["state"] in ("falhou", "interrompida"):
    st.error(f"Execução {run['state']} (código {run['returncode']}). Veja o log abaixo.")

p = cfg["params"]
st.caption(
    f"Dataset: {cfg['dataset']['path']} · {p['n_per_class']} imagens/classe · "
    f"{p['repeats']} repetições · vetor {p['size']}×{p['size']} · {p['workers']} workers · "
    f"semente {p['seed']} · semente GrabCut: "
    f"{'desativada' if p['gc_seed'] is None else p['gc_seed']}"
    + (f" · Nota: {cfg['note']}" if cfg.get("note") else ""))

summ = res["summary"]
per = res["per_repeat"]

if summ is not None and len(summ):
    tab_tab, tab_graf, tab_cm, tab_img, tab_arq = st.tabs(
        ["Tabela", "Gráficos", "Matriz de confusão", "Painéis de imagens", "Arquivos"])

    with tab_tab:
        show = pd.DataFrame({
            "método": summ["method"],
            "acurácia (%)": summ["accuracy_mean_%"].round(2),
            "acurácia dp": summ["accuracy_std_%"].round(2),
            "precision (%)": summ["precision_mean_%"].round(2),
            "precision dp": summ["precision_std_%"].round(2),
            "recall (%)": summ["recall_mean_%"].round(2),
            "recall dp": summ["recall_std_%"].round(2),
            "F1 (%)": summ["f1_mean_%"].round(2),
            "F1 dp": summ["f1_std_%"].round(2),
            "tempo total (s)": summ["extract_time_total_s"].round(2),
            "tempo/imagem (ms)": summ["algo_time_per_image_mean_ms"].round(3),
            "falhas GrabCut": summ["grabcut_failures"],
            "inits degeneradas": summ["grabcut_degenerate_inits"],
        })
        st.dataframe(show, hide_index=True, width="stretch")
        st.caption(
            "Média ± desvio-padrão (populacional, como no crack.py) entre as repetições. "
            "Classe positiva: Positive. **Tempo total**: tempo de relógio do método no lote "
            "paralelo, incluindo leitura e redimensionamento (depende dos workers e do cache "
            "de disco). **Tempo/imagem**: média do tempo só do algoritmo em cada imagem, "
            "medido dentro do worker (1 thread do OpenCV).")

    with tab_graf:
        d = summ.rename(columns={"accuracy_mean_%": "acc", "accuracy_std_%": "sd"})
        d["lo"], d["hi"] = d["acc"] - d["sd"], d["acc"] + d["sd"]
        order = list(d.sort_values("acc", ascending=False)["method"])
        base = alt.Chart(d).encode(y=alt.Y("method:N", sort=order, title=None, axis=YAX))
        acc = (base.mark_bar().encode(
                   x=alt.X("acc:Q", title="Acurácia média (%)",
                           scale=alt.Scale(domain=[0, 100])),
                   tooltip=["method", alt.Tooltip("acc:Q", format=".2f"),
                            alt.Tooltip("sd:Q", format=".2f", title="dp")])
               + base.mark_errorbar(color="#8A949A", thickness=2).encode(
                   x=alt.X("lo:Q", title="Acurácia média (%)"), x2="hi:Q")
               + base.mark_text(align="left", dx=4, color="#8A949A").encode(
                   x=alt.X("hi:Q", title="Acurácia média (%)"),
                   text=alt.Text("acc:Q", format=".1f")))
        st.markdown("**Acurácia de classificação (média ± dp)**")
        st.altair_chart(acc.properties(height=28 * len(d) + 40), width="stretch")

        m = summ.melt(id_vars="method",
                      value_vars=["precision_mean_%", "recall_mean_%", "f1_mean_%"],
                      var_name="métrica", value_name="valor")
        m["métrica"] = m["métrica"].map({"precision_mean_%": "Precision",
                                         "recall_mean_%": "Recall", "f1_mean_%": "F1"})
        prf = alt.Chart(m).mark_bar().encode(
            y=alt.Y("method:N", sort=order, title=None, axis=YAX),
            yOffset="métrica:N", x=alt.X("valor:Q", title="%", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("métrica:N", legend=alt.Legend(orient="top")),
            tooltip=["method", "métrica", alt.Tooltip("valor:Q", format=".2f")])
        st.markdown("**Precision, Recall e F1 (médias; classe positiva = Positive)**")
        st.altair_chart(prf.properties(height=60 * len(d) + 40), width="stretch")

        def log_dom(col):
            v = summ[col][summ[col] > 0]
            return [float(v.min()) / 2, float(v.max()) * 2] if len(v) else [0.001, 1]

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Tempo por imagem — só o algoritmo (ms, escala log)**")
            t1 = alt.Chart(summ).mark_bar().encode(
                y=alt.Y("method:N", sort=order, title=None, axis=YAX),
                x=alt.X("algo_time_per_image_mean_ms:Q", title="ms por imagem", stack=None,
                        scale=alt.Scale(type="log",
                                        domain=log_dom("algo_time_per_image_mean_ms"))),
                x2=alt.value(0),                     # barra a partir da borda (escala log)
                tooltip=["method", alt.Tooltip("algo_time_per_image_mean_ms:Q", format=".3f")])
            st.altair_chart(t1.properties(height=28 * len(d) + 40), width="stretch")
        with c2:
            st.markdown("**Tempo total do método no lote (s, escala log)**")
            t2 = alt.Chart(summ).mark_bar().encode(
                y=alt.Y("method:N", sort=order, title=None, axis=YAX),
                x=alt.X("extract_time_total_s:Q", title="segundos", stack=None,
                        scale=alt.Scale(type="log", domain=log_dom("extract_time_total_s"))),
                x2=alt.value(0),
                tooltip=["method", alt.Tooltip("extract_time_total_s:Q", format=".2f")])
            st.altair_chart(t2.properties(height=28 * len(d) + 40), width="stretch")

        st.markdown("**Acurácia × custo por imagem**")
        sc = alt.Chart(d).mark_circle(size=90).encode(
            x=alt.X("algo_time_per_image_mean_ms:Q", scale=alt.Scale(type="log"),
                    title="ms por imagem (log)"),
            y=alt.Y("acc:Q", title="Acurácia média (%)", scale=alt.Scale(zero=False)),
            tooltip=["method", alt.Tooltip("acc:Q", format=".2f"),
                     alt.Tooltip("algo_time_per_image_mean_ms:Q", format=".3f")])
        lbl = sc.mark_text(align="left", dx=7, fontSize=11, color="#8A949A").encode(text="method:N")
        st.altair_chart((sc + lbl).properties(height=320), width="stretch")

    with tab_cm:
        if per is None or not len(per):
            st.caption("Sem predições registradas.")
        else:
            c1, c2 = st.columns(2)
            mth = c1.selectbox("Método", list(per["method"].unique()))
            reps = list(per[per["method"] == mth]["repeat"])
            rep = c2.selectbox("Repetição", reps)
            row = per[(per["method"] == mth) & (per["repeat"] == rep)].iloc[0]
            cm = pd.DataFrame([
                {"real": "Negative", "previsto": "Negative", "n": int(row["tn"])},
                {"real": "Negative", "previsto": "Positive", "n": int(row["fp"])},
                {"real": "Positive", "previsto": "Negative", "n": int(row["fn"])},
                {"real": "Positive", "previsto": "Positive", "n": int(row["tp"])}])
            heat = alt.Chart(cm).mark_rect().encode(
                x=alt.X("previsto:N", title="Previsto"), y=alt.Y("real:N", title="Real"),
                color=alt.Color("n:Q", legend=None, scale=alt.Scale(scheme="blues")))
            txt = alt.Chart(cm).mark_text(fontSize=20, fontWeight="bold").encode(
                x="previsto:N", y="real:N", text="n:Q",
                color=alt.condition(alt.datum.n > cm["n"].max() / 2,
                                    alt.value("white"), alt.value("black")))
            a, b = st.columns([1, 1])
            a.altair_chart((heat + txt).properties(height=240), width="stretch")
            with b:
                st.metric("Acurácia", f"{row['accuracy_%']:.2f} %")
                st.metric("Precision / Recall", f"{row['precision_%']:.2f} / {row['recall_%']:.2f} %")
                st.metric("F1", f"{row['f1_%']:.2f} %")
            st.caption(f"Repetição {rep} (semente dos folds {int(row['fold_seed'])}): cada "
                       "imagem é testada exatamente uma vez nos 2 folds.")
            st.dataframe(per[per["method"] == mth], hide_index=True, width="stretch")

    with tab_img:
        if not res["panels"]:
            st.caption("Nenhum painel gerado.")
        st.caption("Painéis do crack.py: 2 imagens Positive e 2 Negative da amostra; "
                   "original em cima, resultado embaixo.")
        names = list(res["panels"])
        for start in range(0, len(names), 2):
            cols = st.columns(2)
            for col, nm in zip(cols, names[start:start + 2]):
                col.image(str(res["panels"][nm]), caption=nm, width="stretch")
        for dd in res["pcrm_diagnostics"]:
            with st.expander(f"Etapas do PCRM: {dd.name}"):
                pngs = sorted(dd.glob("*.png"))
                for start in range(0, len(pngs), 5):
                    cols = st.columns(5)
                    for col, f in zip(cols, pngs[start:start + 5]):
                        col.image(str(f), caption=f.stem, width="stretch")
                meta = dd / "metadata.txt"
                if meta.exists():
                    st.code(meta.read_text(encoding="utf-8"), language=None)

    with tab_arq:
        files = [("results.csv", "CSV original do crack.py"),
                 ("summary_extended.csv", "Resumo com métricas de classificação e tempos"),
                 ("classification_per_repeat.csv", "Métricas e matriz de confusão por repetição"),
                 ("config.json", "Configuração completa da execução"),
                 ("run.log", "Saída do terminal")]
        for fname, desc in files:
            f = res["dir"] / fname
            if f.exists():
                st.download_button(f"{fname} — {desc}", f.read_bytes(), file_name=
                                   f"{run['run_id']}_{fname}", key=f"dl_{fname}")
        st.caption(f"Pasta da execução: {res['dir']}")
else:
    st.caption("Esta execução não gerou resultados.")

with st.expander("Configuração e log"):
    st.json(cfg)
    st.code(experiments.log_tail(run["run_id"], 200) or "(vazio)", language=None)
