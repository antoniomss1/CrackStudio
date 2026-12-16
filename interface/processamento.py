import streamlit as st

from cracklab import imageio, registry
from interface import widgets

st.title("Processamento individual")

bgr, name, info = widgets.image_input("proc")
if bgr is None:
    st.info("Carregue uma imagem para começar. Formatos: "
            + ", ".join(imageio.ACCEPTED_EXT) + ".")
    st.stop()

left, right = st.columns([1, 3], gap="large")
with left:
    mode = st.radio("Configuração", ["Do crack.py", "Personalizada"], horizontal=True)
    if mode == "Do crack.py":
        preset = st.selectbox("Método", list(registry.PRESETS), format_func=widgets.preset_label,
                              index=list(registry.PRESETS).index("grabcut_otsu"))
        family, params = registry.PRESETS[preset]
        label = preset
        st.caption(registry.FAMILIES[family].description)
        st.code(registry.describe_params(family, params), language=None)
    else:
        family = st.selectbox("Família", list(registry.FAMILIES),
                              format_func=lambda k: registry.FAMILIES[k].title)
        st.caption(registry.FAMILIES[family].description)
        params = widgets.param_widgets(family, "proc")
        label = f"{family}[personalizado]"
    seed = widgets.seed_widget("proc")
    go = st.button("Executar", type="primary", width="stretch")

if go:
    with st.spinner(f"Executando {label}…"):
        try:
            res = registry.run(bgr, family, params, label=label, seed=seed)
        except Exception as e:  # erros do OpenCV ou parâmetros inválidos
            st.error(f"Falha ao executar {label}: {e}")
            st.stop()
    st.session_state["proc_result"] = (info["sha1"], res)

stored = st.session_state.get("proc_result")
with right:
    a, b = st.columns(2)
    a.image(imageio.to_rgb(bgr), caption=f"Original — {name}", width="stretch")
    if stored is None:
        b.info("Escolha o método e clique em Executar.")
    else:
        sha, res = stored
        if sha != info["sha1"]:
            b.warning("O resultado exibido é de outra imagem. Execute novamente.")
        else:
            b.image(res.output, caption=f"Resultado — {res.label}", width="stretch",
                    clamp=True)

if stored is not None and stored[0] == info["sha1"]:
    _, res = stored
    m1, m2, m3 = st.columns(3)
    m1.metric("Tempo de execução", f"{res.seconds * 1000:.1f} ms")
    st_ = imageio.stats(res.output)
    m2.metric("Saída", "binária" if st_["binária"] else "níveis de cinza")
    if st_["binária"]:
        m3.metric("Pixels brancos", f"{st_['pixels brancos (%)']} %")
    else:
        m3.metric("Intensidade média", st_["intensidade média"])
    if res.family == "grabcut" and (res.grabcut_failures or res.grabcut_degenerate):
        st.warning("GrabCut: "
                   + ("inicialização degenerada (menos de 50 pixels em uma das classes); "
                      "a saída é a própria máscara inicial." if res.grabcut_degenerate
                      else "cv2.grabCut lançou erro; a saída é a máscara inicial."))
    st.caption(f"Polaridade da saída: {registry.POLARITY[res.family]}.")
    if res.stages:
        with st.expander("Etapas intermediárias e metadados", expanded=True):
            widgets.show_stages(res, bgr)
    with st.expander("Registro da execução"):
        st.json({"método": res.label, "família": res.family, "parâmetros": res.params,
                 "tempo_s": round(res.seconds, 5), "semente_opencv": res.seed, "entrada": info,
                 "grabcut_falhas": res.grabcut_failures,
                 "grabcut_inits_degeneradas": res.grabcut_degenerate,
                 "metadados": res.metadata})
    st.download_button("Baixar resultado (PNG)", imageio.encode_png(res.output),
                       file_name=f"{name.rsplit('.', 1)[0]}_{res.label}.png", mime="image/png")
    st.caption("Pixels brancos e intensidade média descrevem a saída; não medem a qualidade "
               "da segmentação (o dataset não tem máscaras de referência por pixel).")
