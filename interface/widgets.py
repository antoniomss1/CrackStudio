"""Componentes de interface reutilizados pelas páginas."""
import hashlib

import streamlit as st

from cracklab import imageio, registry


def image_input(key, allow_camera=True):
    """Upload (ou câmera) -> (bgr, nome, info) ou (None, None, None)."""
    sources = ["Arquivo", "Câmera"] if allow_camera else ["Arquivo"]
    src = st.radio("Origem da imagem", sources, horizontal=True, key=f"{key}_src")
    if src == "Arquivo":
        f = st.file_uploader("Carregue uma imagem", type=imageio.ACCEPTED_EXT, key=f"{key}_file")
    else:
        f = st.camera_input("Capture uma imagem", key=f"{key}_cam")
    if f is None:
        return None, None, None
    data = f.getvalue()
    try:
        bgr = imageio.decode(data)
    except imageio.ImageLoadError as e:
        st.error(str(e))
        return None, None, None

    h, w = bgr.shape[:2]
    info = {"arquivo": getattr(f, "name", "camera.png"), "tamanho original": f"{w}×{h}",
            "redução": "nenhuma"}
    if max(h, w) > 1024:
        st.warning(f"Imagem grande ({w}×{h}). O GrabCut pode levar muito tempo nesse tamanho.")
        if st.checkbox("Reduzir o maior lado para 1024 px antes de processar", value=True,
                       key=f"{key}_shrink"):
            bgr, fct = imageio.limit_size(bgr, 1024)
            info["redução"] = f"fator {fct:.3f} → {bgr.shape[1]}×{bgr.shape[0]}"
    info["sha1"] = hashlib.sha1(data).hexdigest()[:10]
    return bgr, info["arquivo"], info


def param_widgets(family_key, key, initial=None):
    """Widgets gerados a partir dos parâmetros que as funções originais aceitam."""
    fam = registry.FAMILIES[family_key]
    values = registry.full_params(family_key, initial or {})
    out = {}
    if not fam.params:
        st.caption("Este método não tem parâmetros.")
    for p in fam.params:
        wkey = f"{key}_{family_key}_{p.name}"
        if p.kind == "choice":
            out[p.name] = st.selectbox(p.label, p.choices, index=p.choices.index(values[p.name]),
                                       format_func=lambda c, p=p: p.labels.get(c, c),
                                       help=p.help or None, key=wkey)
        elif p.kind == "int":
            out[p.name] = st.slider(p.label, int(p.min), int(p.max), int(values[p.name]),
                                    step=int(p.step), help=p.help or None, key=wkey)
        elif p.kind == "float":
            out[p.name] = st.slider(p.label, float(p.min), float(p.max), float(values[p.name]),
                                    step=float(p.step), help=p.help or None, key=wkey)
        elif p.kind == "bool":
            out[p.name] = st.checkbox(p.label, bool(values[p.name]), help=p.help or None, key=wkey)
    return out


def show_stages(res, bgr, ncols=3):
    """Etapas intermediárias que o próprio algoritmo devolve (hoje: PCRM)."""
    if not res.stages:
        return
    items = list(res.stages.items())
    for start in range(0, len(items), ncols):
        cols = st.columns(ncols)
        for col, (k, img) in zip(cols, items[start:start + ncols]):
            col.image(img, caption=registry.PCRM_STAGE_LABELS.get(k, k), width="stretch")
    over = registry.crack_overlay(bgr, res.output, crack_value=0)
    c1, c2 = st.columns([1, 2])
    c1.image(imageio.to_rgb(over), caption="Sobreposição: pixels pretos da máscara em vermelho",
             width="stretch")
    with c2:
        meta = {k: v for k, v in res.metadata.items() if not k.endswith("_sample")}
        st.dataframe([{"campo": k, "valor": str(v)} for k, v in meta.items()],
                     hide_index=True, width="stretch")


def preset_label(name):
    fam, _ = registry.PRESETS[name]
    return f"{name}  ({registry.FAMILIES[fam].title}, {registry.PRESET_ORIGIN[name]})"


def seed_widget(key):
    """Semente opcional do RNG do OpenCV (afeta apenas o GrabCut)."""
    fix = st.checkbox("Fixar semente do OpenCV (reprodutibilidade do GrabCut)", value=False,
                      key=f"{key}_fixseed",
                      help="O GrabCut inicializa seus modelos com k-means usando o gerador "
                           "global do OpenCV. Sem semente (comportamento do crack.py), "
                           "o resultado pode mudar entre execuções.")
    if not fix:
        return None
    return st.number_input("Semente", 0, 2**31 - 1, 0, key=f"{key}_seed")
