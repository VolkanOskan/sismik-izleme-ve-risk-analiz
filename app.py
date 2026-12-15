import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf

st.set_page_config(
    page_title="Sismik İzleme ve Risk Analiz Paneli",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Üst header ve Deploy alanı */
    header[data-testid="stHeader"] {
        background-color: #F4F6F9 !important;
        border-bottom: 1px solid #CBD5E1 !important;
    }
    [data-testid="stToolbar"] {
        background-color: #F4F6F9 !important;
    }
    [data-testid="stToolbar"] button,
    [data-testid="stToolbar"] a,
    [data-testid="stToolbar"] span {
        color: #0F172A !important;
    }

    /* Genel açık zemin ve koyu yazılar */
    .stApp, .stApp p, .stApp span, .stApp label, .stApp div,
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    [data-testid="stCaptionContainer"],
    [data-testid="stWidgetLabel"] p,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {
        color: #0F172A !important;
    }

    .stApp {
        background-color: #F4F6F9 !important;
    }

    section[data-testid="stSidebar"] {
        background-color: #E2E8F0 !important;
        border-right: 1px solid #CBD5E1 !important;
    }
    section[data-testid="stSidebar"] * {
        color: #0F172A !important;
    }

    /* Sayısal ve açılır giriş kutuları */
    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div,
    input[type="number"],
    input[type="text"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border-color: #94A3B8 !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="input"] input,
    button[data-testid="stNumberInputStepDown"],
    button[data-testid="stNumberInputStepUp"] {
        color: #0F172A !important;
        background-color: #F8FAFC !important;
    }

    ul[role="listbox"], li[role="option"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }

    /* CSV yükleme alanı ve yüklenen dosya kartı açık zemin */
    [data-testid="stFileUploader"] > div,
    [data-testid="stFileUploader"] section {
        background-color: #FFFFFF !important;
        border: 1px dashed #64748B !important;
        color: #0F172A !important;
    }
    [data-testid="stFileUploader"] button {
        background-color: #E2E8F0 !important;
        color: #0F172A !important;
        border: 1px solid #94A3B8 !important;
    }
    [data-testid="stFileUploader"] ul,
    [data-testid="stFileUploader"] li,
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
    [data-testid="stFileUploader"] [class*="uploadedFile"],
    [data-testid="stFileUploader"] section ~ div,
    [data-testid="stFileUploader"] section ~ div > div,
    [data-testid="stFileUploader"] section ~ div > div > div {
        background-color: #E2E8F0 !important;
        color: #0F172A !important;
        border-color: #CBD5E1 !important;
    }
    [data-testid="stFileUploader"] li *,
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] *,
    [data-testid="stFileUploader"] [class*="uploadedFile"] *,
    [data-testid="stFileUploader"] section ~ div * {
        color: #0F172A !important;
    }
    [data-testid="stFileUploader"] svg {
        color: #0F172A !important;
        fill: #0F172A !important;
    }

    /* Onay kutusu (Checkbox) */
    [data-testid="stCheckbox"] label > div:first-child,
    [data-testid="stCheckbox"] span[role="checkbox"],
    [data-testid="stCheckbox"] input[type="checkbox"] {
        background-color: #FFFFFF !important;
        border: 1.5px solid #0F4C81 !important;
        accent-color: #0F4C81 !important;
    }
    [data-testid="stCheckbox"] label > div:first-child[data-checked="true"],
    [data-testid="stCheckbox"] span[role="checkbox"][aria-checked="true"] {
        background-color: #0F4C81 !important;
        border-color: #0F4C81 !important;
    }

    /* Metrik kartları */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-left: 4px solid #0F4C81 !important;
        padding: 12px 16px !important;
        border-radius: 6px !important;
    }
    div[data-testid="stMetricLabel"] * {
        color: #475569 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] * {
        color: #0F172A !important;
    }

    /* Sekmeler */
    button[data-baseweb="tab"] {
        color: #334155 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #0F4C81 !important;
        border-bottom-color: #0F4C81 !important;
        font-weight: 700 !important;
    }

    /* Standart ve indirme butonları */
    .stButton > button[kind="primary"] {
        background-color: #0F4C81 !important;
        border-color: #0F4C81 !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    .stButton > button[kind="primary"] * {
        color: #FFFFFF !important;
    }
    .stButton > button[kind="secondary"] {
        background-color: #FFFFFF !important;
        border: 1px solid #94A3B8 !important;
        color: #0F172A !important;
    }
    .stButton > button[kind="secondary"] * {
        color: #0F172A !important;
    }

    [data-testid="stDownloadButton"] > button {
        background-color: #0F4C81 !important;
        border: 1px solid #0F4C81 !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    [data-testid="stDownloadButton"] > button * {
        color: #FFFFFF !important;
    }

    /* DataFrame / tablo açık zemin ve koyu metin */
    [data-testid="stDataFrame"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 6px !important;
        --gdg-bg-cell: #FFFFFF !important;
        --gdg-bg-cell-medium: #F8FAFC !important;
        --gdg-bg-header: #E2E8F0 !important;
        --gdg-bg-header-has-focus: #CBD5E1 !important;
        --gdg-bg-header-hovered: #CBD5E1 !important;
        --gdg-text-dark: #0F172A !important;
        --gdg-text-medium: #334155 !important;
        --gdg-text-light: #64748B !important;
        --gdg-text-header: #0F172A !important;
        --gdg-border-color: #CBD5E1 !important;
        --gdg-accent-color: #0F4C81 !important;
        --gdg-accent-light: #E0F2FE !important;
    }
    [data-testid="stDataFrame"] > div,
    [data-testid="stDataFrame"] canvas {
        background-color: #FFFFFF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

components.html(
    """
    <script>
    (function() {
        const parentDoc = window.parent.document;
        function fixUploaderCards() {
            const uploaders = parentDoc.querySelectorAll('[data-testid="stFileUploader"]');
            uploaders.forEach(up => {
                const els = up.querySelectorAll('div, li, span, small, p');
                els.forEach(el => {
                    if (el.closest('section')) return;
                    const bg = window.getComputedStyle(el).backgroundColor;
                    if (bg && bg !== 'rgba(0, 0, 0, 0)' && bg !== 'transparent') {
                        const m = bg.match(/\\d+/g);
                        if (m && m.length >= 3) {
                            const brightness = (Number(m[0]) + Number(m[1]) + Number(m[2])) / 3;
                            if (brightness < 120) {
                                el.style.setProperty('background-color', '#E2E8F0', 'important');
                                el.style.setProperty('color', '#0F172A', 'important');
                            }
                        }
                    }
                    if (el.textContent && el.textContent.trim().length > 0 && !el.closest('button')) {
                        el.style.setProperty('color', '#0F172A', 'important');
                    }
                });
            });
        }
        fixUploaderCards();
        const observer = new MutationObserver(fixUploaderCards);
        observer.observe(parentDoc.body, { childList: true, subtree: true });
    })();
    </script>
    """,
    height=0,
)

FIELD_LABELS = {
    "seismic": ("Sismik Aktivite", "a: düşük/normal, b: yüksek"),
    "seismoacoustic": ("Sismoakustik Durum", "a/b: normal-orta, c: yüksek"),
    "shift": ("Vardiya Türü", "N: gece vardiyası, W: iş vardiyası"),
    "hazard": ("Tehlike Değerlendirmesi", "a: düşük, b: orta, c: yüksek"),
    "genergy": ("Genel Sismik Enerji", "Genel enerji ölçümü"),
    "gpuls": ("Genel Darbe Sayısı", "Genel sismik darbe/atım sayısı"),
    "gdenergy": ("Enerji Farkı", "Kısa-uzun pencere enerji farkı"),
    "gdpuls": ("Darbe Farkı", "Kısa-uzun pencere darbe farkı"),
    "nbumps": ("Toplam Sarsıntı Sayısı", "Toplam sarsıntı sayısı"),
    "nbumps2": ("Düşük Enerji Bandı (2)", "Düşük enerji bandındaki sarsıntı"),
    "nbumps3": ("Orta-Düşük Bandı (3)", "Orta-düşük enerji bandı"),
    "nbumps4": ("Orta Enerji Bandı (4)", "Orta enerji bandı"),
    "nbumps5": ("Orta-Yüksek Bandı (5)", "Orta-yüksek enerji bandı"),
    "nbumps6": ("Yüksek Enerji Bandı (6)", "Yüksek enerji bandı 6"),
    "nbumps7": ("Yüksek Enerji Bandı (7)", "Yüksek enerji bandı 7"),
    "nbumps89": ("Çok Yüksek Bandı (8-9)", "En yüksek enerji bandı (8-9)"),
    "energy": ("Son Vardiya Enerjisi", "Toplam sarsıntı enerjisi"),
    "maxenergy": ("Maksimum Sarsıntı Enerjisi", "En büyük tekil sarsıntı enerjisi"),
}

CSV_COL_RENAME = {
    "seismic": "Sismik Aktivite",
    "seismoacoustic": "Sismoakustik Durum",
    "shift": "Vardiya Türü",
    "genergy": "Genel Sismik Enerji",
    "gpuls": "Genel Darbe Sayısı",
    "gdenergy": "Enerji Farkı",
    "gdpuls": "Darbe Farkı",
    "hazard": "Tehlike Değerlendirmesi",
    "nbumps": "Toplam Sarsıntı Sayısı",
    "nbumps2": "Düşük Enerji Bandı (2)",
    "nbumps3": "Orta-Düşük Bandı (3)",
    "nbumps4": "Orta Enerji Bandı (4)",
    "nbumps5": "Orta-Yüksek Bandı (5)",
    "nbumps6": "Yüksek Enerji Bandı (6)",
    "nbumps7": "Yüksek Enerji Bandı (7)",
    "nbumps89": "Çok Yüksek Bandı (8-9)",
    "energy": "Son Vardiya Enerjisi",
    "maxenergy": "Maksimum Sarsıntı Enerjisi",
    "class": "Gerçek Sınıf",
}

NORMAL_TEST_1 = {
    "seismic": "a",
    "seismoacoustic": "a",
    "shift": "N",
    "genergy": 14720.0,
    "gpuls": 33.0,
    "gdenergy": -70.0,
    "gdpuls": -79.0,
    "hazard": "a",
    "nbumps": 1.0,
    "nbumps2": 0.0,
    "nbumps3": 1.0,
    "nbumps4": 0.0,
    "nbumps5": 0.0,
    "nbumps6": 0.0,
    "nbumps7": 0.0,
    "nbumps89": 0.0,
    "energy": 2000.0,
    "maxenergy": 2000.0,
}

NORMAL_TEST_2 = {
    "seismic": "a",
    "seismoacoustic": "a",
    "shift": "W",
    "genergy": 63760.0,
    "gpuls": 195.0,
    "gdenergy": -73.0,
    "gdpuls": -65.0,
    "hazard": "a",
    "nbumps": 0.0,
    "nbumps2": 0.0,
    "nbumps3": 0.0,
    "nbumps4": 0.0,
    "nbumps5": 0.0,
    "nbumps6": 0.0,
    "nbumps7": 0.0,
    "nbumps89": 0.0,
    "energy": 0.0,
    "maxenergy": 0.0,
}

TEHLIKE_TEST_1 = {
    "seismic": "b",
    "seismoacoustic": "b",
    "shift": "W",
    "genergy": 1766860.0,
    "gpuls": 3915.0,
    "gdenergy": 295.0,
    "gdpuls": 313.0,
    "hazard": "c",
    "nbumps": 9.0,
    "nbumps2": 5.0,
    "nbumps3": 5.0,
    "nbumps4": 3.0,
    "nbumps5": 1.0,
    "nbumps6": 0.0,
    "nbumps7": 0.0,
    "nbumps89": 0.0,
    "energy": 114400.0,
    "maxenergy": 100000.0,
}

TEHLIKE_TEST_2 = {
    "seismic": "b",
    "seismoacoustic": "b",
    "shift": "W",
    "genergy": 1514120.0,
    "gpuls": 3023.0,
    "gdenergy": 180.0,
    "gdpuls": 200.0,
    "hazard": "c",
    "nbumps": 8.0,
    "nbumps2": 5.0,
    "nbumps3": 4.0,
    "nbumps4": 2.0,
    "nbumps5": 1.0,
    "nbumps6": 0.0,
    "nbumps7": 0.0,
    "nbumps89": 0.0,
    "energy": 89400.0,
    "maxenergy": 80000.0,
}


@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model("sismik_ysa_model.keras")
    bundle = joblib.load("on_isleme.joblib")
    return model, bundle


try:
    model, bundle = load_assets()
except Exception as e:
    st.error(f"Model dosyaları bulunamadı. Önce 'python egit.py' çalıştırın. Hata: {e}")
    st.stop()

ohe = bundle["ohe"]
scaler = bundle["scaler"]
cat_cols = bundle["cat_cols"]
num_cols = bundle["num_cols"]
cat_categories = bundle["cat_categories"]
num_defaults = bundle["num_defaults"]
metrics = bundle.get("metrics", {})


def init_form_state():
    if "active_mode" not in st.session_state:
        st.session_state["active_mode"] = "Kendi Değerim"

    for col in cat_cols:
        valid_cat = cat_categories[col][0]

        custom_key = f"custom_{col}"
        if custom_key not in st.session_state:
            st.session_state[custom_key] = valid_cat

        view_key = f"view_{col}"
        if view_key not in st.session_state:
            st.session_state[view_key] = valid_cat

    for col in num_cols:
        custom_key = f"custom_{col}"
        if custom_key not in st.session_state:
            st.session_state[custom_key] = 0.0

        view_key = f"view_{col}"
        if view_key not in st.session_state:
            st.session_state[view_key] = 0.0


def switch_to_custom():
    st.session_state["active_mode"] = "Kendi Değerim"
    for col in cat_cols:
        st.session_state[f"view_{col}"] = st.session_state[f"custom_{col}"]
    for col in num_cols:
        st.session_state[f"view_{col}"] = float(st.session_state[f"custom_{col}"])


def apply_preset(mode_name: str, preset_dict: dict):
    st.session_state["active_mode"] = mode_name
    for col in cat_cols:
        if col in preset_dict and preset_dict[col] in cat_categories[col]:
            st.session_state[f"view_{col}"] = preset_dict[col]
    for col in num_cols:
        if col in preset_dict:
            st.session_state[f"view_{col}"] = float(preset_dict[col])


def sync_custom_if_needed(col: str, is_cat: bool):
    if st.session_state.get("active_mode") == "Kendi Değerim":
        val = st.session_state[f"view_{col}"]
        st.session_state[f"custom_{col}"] = val if is_cat else float(val)


def prepare_features(df_in: pd.DataFrame) -> np.ndarray:
    df_clean = df_in.drop(columns=["class", "Gerçek Sınıf"], errors="ignore").copy()
    for col in cat_cols:
        if col not in df_clean.columns:
            df_clean[col] = cat_categories[col][0]
        df_clean[col] = df_clean[col].astype(str)

    for col in num_cols:
        if col not in df_clean.columns:
            df_clean[col] = num_defaults[col]
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce").fillna(num_defaults[col])

    X_cat = ohe.transform(df_clean[cat_cols])
    X_num = scaler.transform(df_clean[num_cols].astype(float))
    return np.hstack([X_num, X_cat])


init_form_state()

with st.sidebar:
    st.header("Model ve Karar Ayarları")
    threshold = st.slider(
        "Tehlike Karar Eşiği",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Sınıf 1 olasılığı bu eşiğin üzerindeyse kayıt 'Tehlikeli' olarak sınıflandırılır.",
    )
    st.markdown("---")
    st.caption("Mimari: Giriş(24) → Dense(64)+BN+Dropout → Dense(32)+BN+Dropout → Sigmoid(1)")

st.title("Yeraltı Sismik Sarsıntı Risk Değerlendirme Konsolu")
st.write("Sismoakustik ve enerji sensörü verilerinden tehlikeli sismik hareket (Sınıf 1) olasılığını hesaplar.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Makro F1 Skoru", f"{metrics.get('macro_f1', 0):.4f}")
m2.metric("Ağırlıklı F1 Skoru", f"{metrics.get('weighted_f1', 0):.4f}")
m3.metric("Tehlikeli Sınıf F1", f"{metrics.get('class1_f1', 0):.4f}")
m4.metric("MCC Katsayısı", f"{metrics.get('mcc', 0):.4f}")

st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["Tekil Ölçüm Analizi", "Toplu CSV Analizi ve Dışa Aktarım"])

with tab1:
    active_mode = st.session_state["active_mode"]
    st.markdown(f"#### Giriş Modu ve Hazır Test Senaryoları — Aktif: **{active_mode}**")
    c0, p1, p2, p3, p4 = st.columns([1.2, 1.1, 1.1, 1.1, 1.1])
    with c0:
        if st.button(
            "Kendi Değerim",
            use_container_width=True,
            type="primary" if active_mode == "Kendi Değerim" else "secondary",
        ):
            switch_to_custom()
            st.rerun()
    with p1:
        if st.button(
            "Normal Test 1",
            use_container_width=True,
            type="primary" if active_mode == "Normal Test 1" else "secondary",
        ):
            apply_preset("Normal Test 1", NORMAL_TEST_1)
            st.rerun()
    with p2:
        if st.button(
            "Normal Test 2",
            use_container_width=True,
            type="primary" if active_mode == "Normal Test 2" else "secondary",
        ):
            apply_preset("Normal Test 2", NORMAL_TEST_2)
            st.rerun()
    with p3:
        if st.button(
            "Tehlike Test 1",
            use_container_width=True,
            type="primary" if active_mode == "Tehlike Test 1" else "secondary",
        ):
            apply_preset("Tehlike Test 1", TEHLIKE_TEST_1)
            st.rerun()
    with p4:
        if st.button(
            "Tehlike Test 2",
            use_container_width=True,
            type="primary" if active_mode == "Tehlike Test 2" else "secondary",
        ):
            apply_preset("Tehlike Test 2", TEHLIKE_TEST_2)
            st.rerun()

    st.markdown("---")
    inputs = {}

    st.markdown("#### 1. İstasyon ve Vardiya Durumu")
    cat_boxes = st.columns(4)
    for idx, col in enumerate(cat_cols):
        label, tip = FIELD_LABELS.get(col, (col, ""))
        with cat_boxes[idx]:
            inputs[col] = st.selectbox(
                label,
                cat_categories[col],
                key=f"view_{col}",
                help=tip,
                on_change=sync_custom_if_needed,
                args=(col, True),
            )

    st.markdown("#### 2. Enerji ve Darbe Ölçümleri")
    energy_cols = ["genergy", "gpuls", "gdenergy", "gdpuls", "energy", "maxenergy"]
    e_boxes = st.columns(3)
    for idx, col in enumerate(energy_cols):
        label, tip = FIELD_LABELS.get(col, (col, ""))
        with e_boxes[idx % 3]:
            inputs[col] = st.number_input(
                label,
                key=f"view_{col}",
                help=tip,
                on_change=sync_custom_if_needed,
                args=(col, False),
            )

    st.markdown("#### 3. Enerji Bantlarına Göre Sarsıntı Sayıları")
    bump_cols = ["nbumps", "nbumps2", "nbumps3", "nbumps4", "nbumps5", "nbumps6", "nbumps7", "nbumps89"]
    b_boxes = st.columns(4)
    for idx, col in enumerate(bump_cols):
        label, tip = FIELD_LABELS.get(col, (col, ""))
        with b_boxes[idx % 4]:
            inputs[col] = st.number_input(
                label,
                key=f"view_{col}",
                help=tip,
                on_change=sync_custom_if_needed,
                args=(col, False),
            )

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Risk Analizini Çalıştır", type="primary"):
        X_ready = prepare_features(pd.DataFrame([inputs]))
        prob_1 = float(model.predict(X_ready, verbose=0).ravel()[0])
        prob_0 = 1.0 - prob_1
        pred = 1 if prob_1 >= threshold else 0

        res_col1, res_col2 = st.columns([2, 1])
        with res_col1:
            if pred == 1:
                st.error(
                    f"**SONUÇ: YÜKSEK RİSK / TEHLİKELİ SARSINTI (Sınıf 1)** — "
                    f"Hesaplanan Risk Olasılığı: **%{prob_1 * 100:.2f}** (Eşik: %{threshold * 100:.0f})"
                )
            else:
                st.info(
                    f"**SONUÇ: NORMAL SEYİR (Sınıf 0)** — "
                    f"Tehlike Olasılığı: **%{prob_1 * 100:.2f}** (Eşik: %{threshold * 100:.0f})"
                )
            st.progress(min(max(prob_1, 0.0), 1.0), text=f"Tehlike Olasılık Göstergesi: %{prob_1 * 100:.2f}")

        with res_col2:
            st.dataframe(
                pd.DataFrame(
                    {
                        "Durum": ["Normal (0)", "Tehlikeli (1)"],
                        "Olasılık": [round(prob_0, 4), round(prob_1, 4)],
                        "Yüzde (%)": [round(prob_0 * 100, 2), round(prob_1 * 100, 2)],
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

with tab2:
    st.markdown("#### Dışarıdan CSV Dosyası ile Toplu Değerlendirme")
    uploaded = st.file_uploader("Sensör kayıtlarını içeren CSV dosyasını seçin", type=["csv"])
    if uploaded is not None:
        try:
            new_df = pd.read_csv(uploaded)
            if new_df.empty:
                st.warning("Yüklenen CSV dosyası boş.")
            else:
                X_ready = prepare_features(new_df)
                probs_1 = model.predict(X_ready, verbose=0).ravel()
                preds = (probs_1 >= threshold).astype(int)

                total_rows = len(new_df)
                danger_count = int(np.sum(preds == 1))
                normal_count = total_rows - danger_count

                s1, s2, s3 = st.columns(3)
                s1.metric("Toplam Kayıt", total_rows)
                s2.metric("Normal Tahmin (0)", normal_count)
                s3.metric("Tehlikeli Tahmin (1)", danger_count)

                out_df = new_df.rename(columns=CSV_COL_RENAME).copy()
                out_df["Tahmin Sınıfı"] = np.where(preds == 1, "1 (Tehlikeli)", "0 (Normal)")
                out_df["Tehlikeli Olasılığı (%)"] = np.round(probs_1 * 100, 2)

                only_danger = st.checkbox("Sadece 'Tehlikeli (1)' tahmin edilen kayıtları göster")
                display_df = out_df[out_df["Tahmin Sınıfı"] == "1 (Tehlikeli)"] if only_danger else out_df

                st.dataframe(display_df, use_container_width=True, hide_index=True)

                csv_bytes = out_df.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="Tahmin Sonuçlarını CSV Olarak İndir",
                    data=csv_bytes,
                    file_name="sismik_tahmin_sonuclari.csv",
                    mime="text/csv",
                )
        except Exception as e:
            st.error(f"CSV işlenirken hata oluştu: {e}")