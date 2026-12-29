
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski


# =========================================================
# 1. SAYFA AYARLARI
# =========================================================

st.set_page_config(
    page_title="Molecular Permeability AI",
    page_icon="🧪",
    layout="wide"
)

BASE = Path(__file__).resolve().parent


# =========================================================
# 2. DOSYA YOLLARI
# =========================================================

MODEL1_PATH = BASE / "models/advanced_model1/model1_gradient_boosting.pkl"

MODEL2_PATH = BASE / "models/advanced_model2/model2_random_forest.pkl"
MODEL2_INFO_PATH = BASE / "models/advanced_model2/model2_model_info.json"

MODEL3_PATH = BASE / "data/processed/model3/MODEL3_COMPARISON_SUMMARY.csv"

MODEL4_PATH = BASE / "data/processed/MODEL4_FINAL_1998_OZELLIK.csv"
MODEL4_CANDIDATES_PATH = BASE / "data/processed/MODEL4_FINAL_1998_KOMBINASYON.csv"

MODEL1_SHAP_IMPORTANCE = BASE / "data/processed/MODEL1_SHAP_IMPORTANCE.png"
MODEL1_SHAP_SUMMARY = BASE / "data/processed/MODEL1_SHAP_SUMMARY.png"

MODEL2_SHAP_IMPORTANCE = BASE / "data/processed/MODEL2_SHAP_IMPORTANCE.png"
MODEL2_SHAP_SUMMARY = BASE / "data/processed/MODEL2_SHAP_SUMMARY.png"


# =========================================================
# 3. VERİ VE MODEL FONKSİYONLARI
# =========================================================

def read_csv_safe(path):
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp1254")


def calculate_descriptors(smiles):
    """SMILES üzerinden RDKit ile moleküler özellik hesaplar."""

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError("Geçersiz SMILES yapısı.")

    return {
        "Molecular_Weight": Descriptors.MolWt(mol),
        "MolLogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol),
        "Rotatable_Bonds": Lipinski.NumRotatableBonds(mol)
    }


@st.cache_resource
def load_models():
    model1 = joblib.load(MODEL1_PATH)
    model2 = joblib.load(MODEL2_PATH)
    return model1, model2


@st.cache_data
def load_data():
    model3 = read_csv_safe(MODEL3_PATH)
    model4 = read_csv_safe(MODEL4_PATH)
    candidates = read_csv_safe(MODEL4_CANDIDATES_PATH)

    with open(MODEL2_INFO_PATH, "r", encoding="utf-8") as f:
        model2_info = json.load(f)

    return model3, model4, candidates, model2_info


def show_shap_images(importance_path, summary_path):
    st.subheader("SHAP ile model yorumlanabilirliği")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Özellik önem sıralaması")

        if importance_path.exists():
            st.image(
                str(importance_path),
                use_container_width=True
            )
        else:
            st.info("Özellik önem grafiği bulunamadı.")

    with col2:
        st.write("SHAP özet grafiği")

        if summary_path.exists():
            st.image(
                str(summary_path),
                use_container_width=True
            )
        else:
            st.info("SHAP özet grafiği bulunamadı.")


def scientific_section(title, sections):
    """Model sayfalarında açılır bilimsel açıklama alanı oluşturur."""

    with st.expander(title, expanded=False):
        for heading, explanation in sections:
            st.markdown(f"**{heading}**")
            st.write(explanation)


def show_descriptors(features):
    df = pd.DataFrame([features])
    st.dataframe(df, use_container_width=True)


# =========================================================
# 4. DOSYA KONTROLÜ
# =========================================================

required_files = [
    MODEL1_PATH,
    MODEL2_PATH,
    MODEL2_INFO_PATH,
    MODEL3_PATH,
    MODEL4_PATH,
    MODEL4_CANDIDATES_PATH
]

missing_files = [p for p in required_files if not p.exists()]

if missing_files:
    st.error("Gerekli dosyalar bulunamadı:")

    for path in missing_files:
        st.write(str(path.relative_to(BASE)))

    st.stop()


# =========================================================
# 5. MODELLERİ VE VERİLERİ YÜKLE
# =========================================================

try:
    model1, model2 = load_models()

    model3, model4, candidates, model2_info = load_data()

except Exception as e:
    st.error(f"Model veya veri yükleme hatası: {e}")
    st.stop()


# =========================================================
# 6. BAŞLIK VE MENÜ
# =========================================================

st.title("🧪 Molecular Permeability AI Platform")

st.write(
    "Moleküllerin bitki kütikulası ve yapay fosfolipit "
    "membran modellerindeki geçirgenlik özelliklerini inceleyen "
    "araştırma platformu."
)

st.sidebar.title("Navigasyon")

section = st.sidebar.radio(
    "Bölüm seçin",
    [
        "Ana Sayfa",
        "Model 1 - GIT-PAMPA",
        "Model 2 - Bitki Kütikulası",
        "Model 3 - Karşılaştırma",
        "Model 4 - Molekül Kombinasyonları"
    ]
)


# =========================================================
# 7. ANA SAYFA
# =========================================================

if section == "Ana Sayfa":

    st.header("Proje Genel Bakışı")

    st.write(
        "Bu platform, moleküllerin farklı biyolojik ve yapay "
        "membran modellerindeki geçiş özelliklerini incelemek "
        "amacıyla hazırlanmıştır."
    )

    st.write(
        "İlk iki modül makine öğrenmesi tabanlı tahmin yapar. "
        "Üçüncü modül deneysel literatür verilerini karşılaştırır. "
        "Dördüncü modül ise molekül kombinasyonlarının ağırlıklı "
        "fizikokimyasal tanımlayıcılarını inceler."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Model 1", "40 molekül")
    c2.metric("Model 2", "59 ölçüm")
    c3.metric("Model 3", "2 ortak molekül")
    c4.metric("Model 4", f"{len(candidates):,} aday")

    st.divider()

    st.subheader("Proje modülleri")

    st.markdown("""
    **Model 1 – GIT-PAMPA**

    Yapay fosfolipit membran modelinde logPe tahmini.

    **Model 2 – Bitki Kütikulası**

    Deneysel permeance verileri üzerinden log10 permeance tahmini.

    **Model 3 – Ortam Karşılaştırması**

    Bitki kütikulası ve GIT-PAMPA ortamlarında ortak bulunan
    moleküllerin deneysel verilerinin karşılaştırılması.

    **Model 4 – Molekül Kombinasyonları**

    İki molekülün farklı molar oranlarında ağırlıklı
    fizikokimyasal tanımlayıcılarının incelenmesi.
    """)

    st.info(
        "Model 3 ve Model 4 bağımsız, eğitilmiş geçirgenlik "
        "tahmin modelleri değildir."
    )

    st.divider()

    st.subheader("Bilimsel yaklaşım")

    st.write(
        "Moleküler özellikler RDKit ile SMILES yapılarından "
        "hesaplanır. Makine öğrenmesi modelleri bu özelliklerden "
        "yararlanarak hedef değişkenleri tahmin eder. SHAP analizi "
        "ise model tahminlerinde özelliklerin katkısını incelemek "
        "için kullanılır."
    )


# =========================================================
# 8. MODEL 1 - GIT PAMPA
# =========================================================

elif section == "Model 1 - GIT-PAMPA":

    st.header("Model 1 - GIT-PAMPA")

    st.write(
        "Bir molekülün fizikokimyasal özelliklerinden "
        "GIT-PAMPA logPe değerini tahmin edin."
    )

    smiles = st.text_input(
        "Molekül SMILES",
        placeholder="Örnek: CCO",
        key="model1_smiles"
    )

    if st.button("GIT-PAMPA Tahmini Yap", type="primary"):

        if not smiles.strip():
            st.warning("Lütfen bir SMILES girin.")

        else:
            try:
                features = calculate_descriptors(smiles)

                feature_order = [
                    "Molecular_Weight",
                    "MolLogP",
                    "TPSA",
                    "HBD",
                    "HBA",
                    "Rotatable_Bonds"
                ]

                X = pd.DataFrame(
                    [[features[x] for x in feature_order]],
                    columns=feature_order
                )

                prediction = model1.predict(X)[0]

                st.subheader("Molekül özellikleri")
                show_descriptors(features)

                st.metric(
                    "Tahmini GIT-PAMPA logPe",
                    f"{prediction:.4f}"
                )

                st.caption(
                    "Bu değer model tahminidir; deneysel ölçüm değildir. "
                    "Tahmin, modelin eğitim kapsamı dışında kalan "
                    "moleküller için belirsizlik taşıyabilir."
                )

            except Exception as e:
                st.error(f"Tahmin yapılamadı: {e}")

    st.divider()

    scientific_section(
        "📘 Model 1 - Bilimsel Açıklama",
        [
            (
                "1. PAMPA yönteminin bilimsel temeli",
                "PAMPA (Parallel Artificial Membrane Permeability Assay), "
                "moleküllerin yapay bir membran bariyerinden pasif "
                "geçiş eğilimini incelemek için kullanılan in vitro "
                "bir yöntemdir. Membran yapısında fosfolipit içeren "
                "sistemler kullanılabilir. Bu projedeki GIT-PAMPA "
                "verileri yapay membran modeline aittir; gerçek "
                "bağırsak dokusu veya hayvan membranı ölçümü olarak "
                "yorumlanmamalıdır."
            ),
            (
                "2. logPe kavramı",
                "Pe, PAMPA deneylerinde kullanılan etkin geçirgenlik "
                "parametresidir. logPe, bu değerin logaritmik "
                "gösterimidir. Logaritmik dönüşüm, geniş aralıklara "
                "yayılmış geçirgenlik değerlerinin analizini "
                "kolaylaştırabilir. Bu modelin çıktısı deneysel "
                "ölçüm değil, eğitim verisinden öğrenilmiş tahmindir."
            ),
            (
                "3. Moleküler özellikler",
                "Molecular Weight molekülün moleküler ağırlığını; "
                "MolLogP lipofiliklik eğilimini; TPSA polar yüzey "
                "alanını; HBD hidrojen bağı donörlerini; HBA hidrojen "
                "bağı alıcılarını; Rotatable Bonds ise dönebilen "
                "bağların sayısını temsil eder. Bu özellikler "
                "molekülün membranla etkileşimleri ve taşınma "
                "davranışıyla ilişkili olabilir."
            ),
            (
                "4. Gradient Boosting algoritması",
                "Gradient Boosting, ardışık karar ağaçları oluşturarak "
                "önceki aşamalardaki tahmin hatalarını azaltmaya "
                "çalışan bir topluluk öğrenmesi yöntemidir. "
                "Regresyon problemlerinde sürekli sayısal değer "
                "tahmin etmek için kullanılabilir."
            ),
            (
                "5. Veri seti ve kapsam",
                "Model 1, 40 moleküllük GIT-PAMPA veri setiyle "
                "hazırlanmıştır. Veri setinin kapsamı sınırlı "
                "olduğundan modelin farklı kimyasal yapılara "
                "genellenebilirliği ayrıca değerlendirilmelidir."
            ),
            (
                "6. Bilimsel sınırlılıklar",
                "PAMPA, pasif membran geçişini inceleyen yapay bir "
                "sistemdir. Gerçek gastrointestinal emilim; "
                "çözünürlük, metabolizma, taşıyıcı proteinler, "
                "bağırsak fizyolojisi ve başka faktörlerden de "
                "etkilenir. Bu nedenle PAMPA tahmini doğrudan "
                "insanlarda emilim veya biyoyararlanım sonucu "
                "olarak yorumlanamaz."
            )
        ]
    )

    st.subheader("Model bilgileri")

    c1, c2 = st.columns(2)

    c1.metric("Veri setindeki molekül", "40")
    c2.metric("Algoritma", "Gradient Boosting")

    st.info(
        "Model 1 için doğrulanmış bağımsız performans metrikleri "
        "henüz bu arayüzde gösterilmemektedir."
    )

    show_shap_images(
        MODEL1_SHAP_IMPORTANCE,
        MODEL1_SHAP_SUMMARY
    )


# =========================================================
# 9. MODEL 2 - BİTKİ KÜTİKULASI
# =========================================================

elif section == "Model 2 - Bitki Kütikulası":

    st.header("Model 2 - Bitki Kütikulası")

    st.write(
        "Molekülün SMILES yapısını ve donör ortam pH bilgisini "
        "girerek log10 permeance tahmini alın."
    )

    smiles = st.text_input(
        "Molekül SMILES",
        placeholder="Örnek: CCO",
        key="model2_smiles"
    )

    pH_known = st.checkbox(
        "Donör ortam pH değeri biliniyor",
        value=True
    )

    donor_pH = None

    if pH_known:
        donor_pH = st.number_input(
            "Donör ortam pH",
            min_value=0.0,
            max_value=14.0,
            value=7.4,
            step=0.1
        )

    if st.button("Kütikula Tahmini Yap", type="primary"):

        if not smiles.strip():
            st.warning("Lütfen bir SMILES girin.")

        else:
            try:
                features = calculate_descriptors(smiles)

                feature_order = [
                    "Molecular_Weight",
                    "MolLogP",
                    "TPSA",
                    "HBD",
                    "HBA",
                    "Rotatable_Bonds",
                    "donor_pH",
                    "pH_missing"
                ]

                if pH_known:
                    pH_value = donor_pH
                    pH_missing = 0
                else:
                    pH_value = np.nan
                    pH_missing = 1

                features["donor_pH"] = pH_value
                features["pH_missing"] = pH_missing

                X = pd.DataFrame(
                    [[features[x] for x in feature_order]],
                    columns=feature_order
                )

                prediction = model2.predict(X)[0]

                st.subheader("Molekül özellikleri")
                show_descriptors(features)

                st.metric(
                    "Tahmini log10 permeance (m/s)",
                    f"{prediction:.4f}"
                )

                st.caption(
                    "Bu değer model tahminidir; deneysel ölçüm değildir. "
                    "Model 2'nin doğrulama sonuçları sınırlı veri "
                    "setine dayanmaktadır."
                )

            except Exception as e:
                st.error(f"Tahmin yapılamadı: {e}")

    st.divider()

    scientific_section(
        "📘 Model 2 - Bilimsel Açıklama",
        [
            (
                "1. Bitki kütikulasının yapısı",
                "Bitki kütikulası, bitki yüzeyini kaplayan ve çevreyle "
                "madde alışverişini düzenleyen koruyucu bir bariyerdir. "
                "Kütikula, kütin matriksi ve onunla ilişkili mum "
                "bileşenleri gibi yapılardan oluşur. Kimyasal "
                "maddelerin bu bariyerden geçişi molekülün özellikleri "
                "ve deney koşullarından etkilenebilir."
            ),
            (
                "2. Permeance ve permeability farkı",
                "Permeance, belirli bir membran sistemi üzerinden "
                "geçişi ifade eden ölçülebilir bir parametredir ve "
                "membran kalınlığı gibi sistem özelliklerinden "
                "etkilenebilir. Permeability coefficient ise "
                "malzemenin içsel geçirgenlik özelliğini ifade eder "
                "ve permeance ile aynı büyüklük değildir. Bu modelin "
                "hedefi deneysel permeance ölçümlerinden türetilen "
                "log10 permeance değeridir."
            ),
            (
                "3. Hedef değişken",
                "Modelin hedef değişkeni log10_permeance_m_s olarak "
                "tanımlanmıştır. Bu ifade, permeance değerinin "
                "m/s birimi üzerinden logaritmik gösterimini "
                "belirtir. Tahmin edilen değer deneysel ölçüm "
                "olarak değerlendirilmemelidir."
            ),
            (
                "4. Donör ortam pH'sı",
                "pH, iyonlaşabilen moleküllerin yük dağılımını "
                "etkileyebilir. Molekülün iyonlaşma durumu, "
                "lipofilikliği ve membranla etkileşimi üzerinden "
                "geçiş davranışını etkileyebilir. Bu nedenle "
                "donör ortam pH bilgisi model girdilerinden "
                "biri olarak kullanılmıştır. pH bilinmiyorsa "
                "eksik değer göstergesi de modele iletilir."
            ),
            (
                "5. Random Forest algoritması",
                "Random Forest, farklı veri örnekleri ve özellik "
                "alt kümeleri kullanılarak oluşturulan çok sayıda "
                "karar ağacının tahminlerini birleştiren bir "
                "topluluk öğrenmesi yöntemidir. Regresyon "
                "problemlerinde ağaç tahminlerinin ortalamasını "
                "kullanır."
            ),
            (
                "6. Veri seti",
                "Model 2 veri seti 59 deneysel permeance ölçümü "
                "ve 23 tekil molekülden oluşmaktadır. Ana hedef "
                "değişken log10_permeance_m_s olarak belirlenmiştir. "
                "Ana veri setine yalnızca deneysel permeance "
                "ölçümleri alınmıştır."
            ),
            (
                "7. Bilimsel sınırlılıklar",
                "Kütikula ölçümleri bitki türü, membran hazırlama "
                "yöntemi, sıcaklık, pH ve deney protokolünden "
                "etkilenebilir. Molekül sayısının sınırlı olması "
                "ve deney koşullarındaki farklılıklar modelin "
                "genellenebilirliğini sınırlandırabilir."
            )
        ]
    )

    st.divider()

    st.subheader("Model 2 performans değerlendirmesi")

    metric_cols = st.columns(3)

    metric_cols[0].metric(
        "Nested LOCO MAE",
        f'{model2_info["nested_loco_MAE"]:.4f}'
    )

    metric_cols[1].metric(
        "Nested LOCO RMSE",
        f'{model2_info["nested_loco_RMSE"]:.4f}'
    )

    metric_cols[2].metric(
        "Nested LOCO R²",
        f'{model2_info["nested_loco_R2"]:.4f}'
    )

    st.caption(
        "Doğrulama yöntemi: Nested Leave-One-Compound-Out. "
        "Metrikler tam veriyle eğitilmiş modelin eğitim başarısı "
        "değil, ayrı doğrulama sürecinin sonuçlarıdır."
    )

    st.write(
        f"Ölçüm sayısı: {model2_info['measurements']} | "
        f"Tekil molekül sayısı: {model2_info['unique_compounds']}"
    )

    with st.expander("Performans metriklerinin bilimsel anlamı"):

        st.markdown("""
        **MAE (Mean Absolute Error):** Tahminlerle gerçek değerler
        arasındaki mutlak farkların ortalamasıdır. Daha düşük
        değer daha düşük ortalama tahmin hatasını gösterir.

        **RMSE (Root Mean Squared Error):** Hataların karelerinin
        ortalamasının kareköküdür. Büyük hatalara MAE'ye göre
        daha fazla ağırlık verir.

        **R² (Coefficient of Determination):** Modelin doğrulama
        verisindeki değişkenliği ne ölçüde açıkladığını gösterir.
        1'e yakın değerler daha iyi uyuma işaret eder; negatif
        değerler modelin ilgili değerlendirmede ortalama
        tahmininden daha kötü performans gösterebildiğini belirtir.

        **Nested LOCO:** Molekülleri grup olarak dışarıda bırakan
        ve model değerlendirmesini molekül bazında yapan bir
        doğrulama yaklaşımıdır. Aynı moleküle ait ölçümlerin
        eğitim ve test taraflarına dağılmasından doğabilecek
        veri sızıntısını azaltmayı amaçlar.
        """)

    show_shap_images(
        MODEL2_SHAP_IMPORTANCE,
        MODEL2_SHAP_SUMMARY
    )


# =========================================================
# 10. MODEL 3 - KARŞILAŞTIRMA
# =========================================================

elif section == "Model 3 - Karşılaştırma":

    st.header(
        "Model 3 - Bitki Kütikulası ve GIT-PAMPA Karşılaştırması"
    )

    st.write(
        "İki ortamda ortak bulunan moleküllerin deneysel "
        "ölçüm özetlerini inceleyin."
    )

    scientific_section(
        "📘 Model 3 - Bilimsel Açıklama",
        [
            (
                "1. Modelin amacı",
                "Bu modül, bitki kütikulası ve GIT-PAMPA gibi "
                "farklı membran sistemlerinde ortak bulunan "
                "moleküllerin deneysel geçirgenlik verilerini "
                "karşılaştırmak amacıyla hazırlanmıştır."
            ),
            (
                "2. Membran sistemlerinin farklılığı",
                "Bitki kütikulası, kütin ve mum bileşenleri içeren "
                "bitkiye özgü bir bariyerdir. PAMPA ise yapay "
                "fosfolipit membran üzerinden pasif geçişi "
                "inceleyen bir deney sistemidir. Bu iki sistem "
                "kimyasal bileşim, yapı ve deney koşulları "
                "bakımından birbirinin aynısı değildir."
            ),
            (
                "3. Logaritmik birim uyumlaştırması",
                "Karşılaştırmada kütikula verileri log10(cm/s) "
                "biçimine dönüştürülerek aynı gösterim altında "
                "incelenir. m/s cinsinden logaritmik değer ile "
                "cm/s cinsinden logaritmik değer arasında "
                "birim dönüşümü yapılırken 100 cm = 1 m "
                "ilişkisi dikkate alınır."
            ),
            (
                "4. Ortak moleküller",
                "Bu veri setinde iki ortamda doğrudan eşleştirilebilen "
                "molekül sayısı sınırlıdır. Bu nedenle sonuçlar "
                "tanımlayıcı ve karşılaştırmalı analiz olarak "
                "sunulmaktadır."
            ),
            (
                "5. İstatistiksel sınırlılık",
                "Yalnızca iki ortak molekül bulunması, geniş kapsamlı "
                "istatistiksel çıkarım veya güvenilir bir bağımsız "
                "makine öğrenmesi modeli geliştirmek için yeterli "
                "değildir. Bu modül bir tahmin modeli değildir."
            )
        ]
    )

    st.divider()

    st.subheader("Deneysel veri özeti")

    st.dataframe(
        model3,
        use_container_width=True
    )

    if model3.empty:
        st.warning("Karşılaştırma veri seti boş.")

    else:
        selected = st.selectbox(
            "Molekül seçin",
            model3["compound"].dropna().tolist()
        )

        row = model3[
            model3["compound"] == selected
        ].iloc[0]

        st.subheader(selected)

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Kütikula ölçüm sayısı",
            int(row["cuticle_measurements"])
        )

        c2.metric(
            "Kütikula medyanı (log10 cm/s)",
            f'{row["cuticle_median_log10_cm_s"]:.4f}'
        )

        c3.metric(
            "GIT-PAMPA logPe",
            f'{row["GIT_PAMPA_logPe"]:.4f}'
        )

        st.write("Kütikula ve GIT-PAMPA değerleri")

        chart_data = pd.DataFrame(
            {
                "Ortam": [
                    "Bitki kütikulası",
                    "GIT-PAMPA"
                ],
                "Log değer": [
                    row["cuticle_median_log10_cm_s"],
                    row["GIT_PAMPA_logPe"]
                ]
            }
        ).set_index("Ortam")

        st.bar_chart(chart_data)

    st.info(
        "Bu bölüm deneysel literatür verilerinin karşılaştırmasını "
        "sunar. İki ortak molekül bulunduğundan bağımsız bir "
        "makine öğrenmesi tahmin modeli olarak değerlendirilmemelidir."
    )


# =========================================================
# 11. MODEL 4 - MOLEKÜL KOMBİNASYONLARI
# =========================================================

elif section == "Model 4 - Molekül Kombinasyonları":

    st.header("Model 4 - Molekül Kombinasyonu Analizi")

    st.write(
        "İki molekülü ve molar oranlarını seçerek hesaplanmış "
        "ağırlıklı tanımlayıcı özellikleri inceleyin."
    )

    scientific_section(
        "📘 Model 4 - Bilimsel Açıklama",
        [
            (
                "1. Modelin amacı",
                "Bu modül, iki farklı molekülün fiziksel karışım "
                "olarak ele alındığı varsayımsal kombinasyonları "
                "incelemek amacıyla hazırlanmıştır. Amaç, "
                "seçilen molar oranlara göre ağırlıklı "
                "fizikokimyasal tanımlayıcıları hesaplamaktır."
            ),
            (
                "2. Fiziksel karışım ve yeni molekül farkı",
                "İki molekülün fiziksel olarak karıştırılması "
                "tek başına yeni bir kovalent molekül oluşturmaz. "
                "Karışımdaki bileşenler kendi kimyasal kimliklerini "
                "korur. Bu nedenle karışım için hesaplanan "
                "ağırlıklı tanımlayıcılar yeni bir tekil molekülün "
                "gerçek moleküler özellikleri olarak yorumlanamaz."
            ),
            (
                "3. Molar oranlar",
                "1:1 oranı iki bileşenin eşit molar miktarını; "
                "1:2 oranı A bileşenine göre iki kat B; "
                "2:1 oranı ise iki kat A bileşenine göre B "
                "miktarını ifade eder."
            ),
            (
                "4. Ağırlıklı tanımlayıcılar",
                "Ağırlıklı moleküler ağırlık, MolLogP, TPSA, "
                "HBD, HBA ve dönebilen bağ değerleri, iki "
                "bileşenin özelliklerinin molar oranlarına "
                "göre ağırlıklandırılmasıyla oluşturulan "
                "karışım indeksleridir. Bunlar deneysel "
                "karışım özelliklerinin ölçümü değildir."
            ),
            (
                "5. Veri havuzu",
                "Son havuzda 37 molekülden oluşturulmuş 666 "
                "benzersiz molekül çifti ve üç farklı oran "
                "kullanılarak toplam 1.998 aday kayıt "
                "bulunmaktadır."
            ),
            (
                "6. Güvenlilik ve etkileşim sınırları",
                "Bu modül klinik etkileşim analizi, ilaç "
                "kombinasyonu önerisi veya güvenlilik "
                "değerlendirmesi yapmaz. Klinik olarak "
                "değerlendirilmemiş kombinasyonlar güvenli "
                "kabul edilemez. Risk işaretli kayıtlar "
                "özellikle dikkatle ele alınmalıdır."
            ),
            (
                "7. Geçirgenlik tahmini sınırı",
                "Bu veri setinde kombinasyonlara ait deneysel "
                "geçirgenlik ölçümleri bulunmamaktadır. Bu "
                "nedenle ağırlıklı indekslerden karışımın "
                "gerçek membran geçirgenliği veya sinerjik "
                "etkisi çıkarılamaz."
            )
        ]
    )

    st.divider()

    pairs = (
        candidates[["component_A", "component_B"]]
        .drop_duplicates()
        .sort_values(["component_A", "component_B"])
    )

    pair_options = [
        (row.component_A, row.component_B)
        for row in pairs.itertuples(index=False)
    ]

    if not pair_options:
        st.warning("Kombinasyon adayı bulunamadı.")
        st.stop()

    selected_pair = st.selectbox(
        "Molekül çifti",
        pair_options,
        format_func=lambda x: f"{x[0]} + {x[1]}"
    )

    ratio_options = ["1:1", "1:2", "2:1"]

    selected_ratio = st.selectbox(
        "Molar oran",
        ratio_options
    )

    result = model4[
        (model4["component_A"] == selected_pair[0]) &
        (model4["component_B"] == selected_pair[1]) &
        (model4["ratio_label"] == selected_ratio)
    ]

    if not result.empty:

        row = result.iloc[0]

        st.subheader("Kombinasyon özellikleri")

        st.write(
            f"**{selected_pair[0]} + {selected_pair[1]}**"
        )

        st.write(f"Seçilen oran: **{selected_ratio}**")

        metrics = {
            "Ağırlıklı Moleküler Ağırlık":
                row["Mixture_Weighted_Molecular_Weight"],

            "Ağırlıklı MolLogP":
                row["Mixture_Weighted_MolLogP"],

            "Ağırlıklı TPSA":
                row["Mixture_Weighted_TPSA"],

            "Ağırlıklı HBD":
                row["Mixture_Weighted_HBD"],

            "Ağırlıklı HBA":
                row["Mixture_Weighted_HBA"],

            "Ağırlıklı Döner Bağ":
                row["Mixture_Weighted_Rotatable_Bonds"]
        }

        cols = st.columns(3)

        for i, (name, value) in enumerate(metrics.items()):
            cols[i % 3].metric(
                name,
                f"{value:.3f}"
            )

        st.write("Tarama durumu:")
        st.warning(str(row["screening_status"]))

        if "analysis_note" in row.index:
            st.write("Analiz notu:")
            st.write(str(row["analysis_note"]))

        st.caption(
            "Ağırlıklı değerler fizikokimyasal tanımlayıcı "
            "indeksleridir. Yeni bir molekülün gerçek "
            "tanımlayıcıları veya geçirgenlik tahmini değildir."
        )

    else:
        st.error("Seçilen kombinasyon için kayıt bulunamadı.")

    st.divider()

    st.subheader("Kombinasyon havuzu")

    st.write(
        f"Toplam aday kayıt: **{len(candidates):,}**"
    )

    st.dataframe(
        candidates[
            [
                "candidate_id",
                "component_A",
                "component_B",
                "ratio_label",
                "screening_status"
            ]
        ],
        use_container_width=True
    )

    st.warning(
        "Klinik olarak değerlendirilmemiş kombinasyonlar "
        "güvenli kabul edilmemelidir. Bu modül ilaç "
        "kombinasyonu önermez."
    )


# =========================================================
# 12. ALT BİLGİ
# =========================================================

st.divider()

st.caption(
    "Molecular Permeability AI | Research and educational use only"
)
