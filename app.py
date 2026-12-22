import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Hillstrom | Campaign uplift", layout="wide")
base = Path(__file__).parent / "reports"
effects = pd.read_csv(base / "effects.csv")
qini = pd.read_csv(base / "qini.csv", index_col=0)
scores = pd.read_csv(base / "scores.csv")
ate = effects.iloc[0]
baseline = effects.iloc[-1]

st.title("Siapa yang sebaiknya menerima email?")
st.write(f"Pada 64.000 pelanggan, email mengubah tingkat pembelian dua minggu "
         f"sebesar **{ate.effect*100:+.3f} poin persentase** "
         f"(IK 95% {ate.low*100:.3f} hingga {ate.high*100:.3f}).")
st.sidebar.header("Skenario kampanye")
model = st.sidebar.selectbox("Model", qini.index.tolist())
pct = st.sidebar.slider("Persentase target", 5, 100, 30, 5)
margin = st.sidebar.number_input("Margin per pembelian ($)", 0., value=30.)
cost = st.sidebar.number_input("Biaya per email ($)", 0., value=0.05, step=.01)
st.sidebar.caption("Margin dan biaya adalah asumsi yang bisa diubah.")
curve = effects[effects.model == model].set_index("pct")
row = curve.loc[pct]
n = round(len(scores) * pct / 100)
a, b, c = st.columns(3)
a.metric("Email dari 19.200 pelanggan uji", f"{n:,}")
b.metric("Estimasi pembelian tambahan", f"{n*row.effect:.1f}",
         f"{n*(row.effect-baseline.effect):+.1f} vs acak")
c.metric("Estimasi laba tambahan", f"${n*(margin*row.effect-cost):,.2f}",
         f"${n*margin*(row.effect-baseline.effect):+,.2f} vs acak")
st.write(f"IK 95% pembelian tambahan pada target ini berkisar dari "
         f"{n*row.low:.1f} hingga {n*row.high:.1f}. "
         f"Target acak diperkirakan menghasilkan {n*baseline.effect:.1f} pembelian tambahan.")
st.subheader("Pembelian tambahan menurut cakupan target")
counts = curve.index * len(scores) / 100
st.line_chart(pd.DataFrame({model: counts * curve.effect,
                            "Acak": counts * baseline.effect}, index=curve.index),
              x_label="Target (%)", y_label="Pembelian tambahan")
st.caption("Estimasi berasal dari selisih tingkat pembelian email dan kontrol dalam "
           "kelompok terpilih. Interval berlaku untuk satu cakupan dengan model tetap. "
           "Uji ulang kebijakan terpilih dalam eksperimen baru.")
selected = scores.sort_values(model, ascending=False, kind="stable").head(n)
st.download_button("Unduh target simulasi (CSV)", selected.to_csv(index=False),
                   "target.csv", "text/csv")
st.caption("row_id adalah indeks baris eksperimen. Skor mengestimasi perubahan probabilitas pembelian.")
with st.expander("Validasi eksperimen dan model"):
    st.write("Qini ternormalisasi dan interval bootstrap 95%. Acak memiliki ekspektasi nol.")
    st.dataframe(qini)
    st.write("Ukuran grup, jumlah pembeli, dan proporsi pembeli")
    st.dataframe(pd.read_csv(base / "arms.csv"))
    st.write("Selisih rata-rata terstandar terhadap kontrol")
    st.dataframe(pd.read_csv(base / "balance.csv", index_col=0))
