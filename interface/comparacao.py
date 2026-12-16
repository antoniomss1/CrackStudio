import pandas as pd
import streamlit as st

from cracklab import algorithms, imageio, registry
from interface import widgets

st.title("Comparação de algoritmos")
st.write("Cada método recebe uma cópia da mesma imagem original; nenhum resultado "
         "é usado como entrada de outro.")

bgr, name, info = widgets.image_input("cmp")
if bgr is None:
    st.info("Carregue uma imagem para comparar métodos.")
    st.stop()

chosen = st.multiselect("Métodos", list(registry.PRESETS), default=algorithms.DEFAULT_METHODS,
                        format_func=widgets.preset_label)
ncols = st.select_slider("Colunas da grade", [2, 3, 4], value=3)
seed = widgets.seed_widget("cmp")

if st.button("Executar comparação", type="primary", disabled=not chosen):
    results, bar = [], st.progress(0.0, text="Iniciando…")
    for i, m in enumerate(chosen):
        bar.progress(i / len(chosen), text=f"Executando {m} ({i + 1}/{len(chosen)})…")
        try:
            results.append(registry.run_preset(bgr, m, seed=seed))
        except Exception as e:
            st.error(f"{m}: {e}")
    bar.empty()
    st.session_state["cmp_result"] = (info["sha1"], results)

stored = st.session_state.get("cmp_result")
if not stored:
    st.stop()
sha, results = stored
if sha != info["sha1"]:
    st.warning("Os resultados abaixo são de outra imagem. Execute novamente.")

tiles = [("original", imageio.to_rgb(bgr), "")] + \
        [(r.label, r.output, f"{r.seconds * 1000:.1f} ms") for r in results]
for start in range(0, len(tiles), ncols):
    cols = st.columns(ncols)
    for col, (lbl, img, t) in zip(cols, tiles[start:start + ncols]):
        col.image(img, caption=f"{lbl}  {t}".strip(), width="stretch", clamp=True)

df = pd.DataFrame([{
    "método": r.label, "família": registry.FAMILIES[r.family].title,
    "origem": registry.PRESET_ORIGIN.get(r.label, ""),
    "parâmetros": registry.describe_params(r.family, r.params),
    "tempo_ms": round(r.seconds * 1000, 2), "semente_opencv": r.seed,
    "saída_binária": imageio.stats(r.output)["binária"],
    "polaridade": registry.POLARITY[r.family],
    "grabcut_falhas": r.grabcut_failures, "grabcut_degenerada": r.grabcut_degenerate,
} for r in results])
st.subheader("Tempos e parâmetros")
st.bar_chart(df.set_index("método")["tempo_ms"], y_label="ms", horizontal=True)
st.dataframe(df, hide_index=True, width="stretch")
st.caption("Tempo de uma execução única, medido com time.perf_counter; varia entre execuções.")
st.download_button("Exportar tabela (CSV)", df.to_csv(index=False).encode("utf-8"),
                   file_name=f"comparacao_{info['arquivo'].rsplit('.', 1)[0]}.csv", mime="text/csv")

traced = [r for r in results if r.stages]
if traced:
    st.subheader("Etapas intermediárias")
    tabs = st.tabs([r.label for r in traced])
    for tab, r in zip(tabs, traced):
        with tab:
            widgets.show_stages(r, bgr)
