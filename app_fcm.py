import csv
import io
import math
import os
import random
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

st.set_page_config(page_title="Fuzzy Clustering", layout="wide")

KOLOM_DEFAULT = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]

DAFTAR_DATASET_BAWAAN = [
    "heart+disease/processed.cleveland.data",
    "heart+disease/processed.hungarian.data",
    "heart+disease/processed.switzerland.data",
    "heart+disease/processed.va.data",
]


def buat_poligon_cluster(titik_x, titik_y, padding=1.06):
    pts = sorted(set(zip(titik_x, titik_y)))
    if len(pts) < 3:
        return pts

    def arah_belok(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    kulit_bawah = []
    for p in pts:
        while len(kulit_bawah) >= 2 and arah_belok(kulit_bawah[-2], kulit_bawah[-1], p) <= 0:
            kulit_bawah.pop()
        kulit_bawah.append(p)

    kulit_atas = []
    for p in reversed(pts):
        while len(kulit_atas) >= 2 and arah_belok(kulit_atas[-2], kulit_atas[-1], p) <= 0:
            kulit_atas.pop()
        kulit_atas.append(p)

    poligon = kulit_bawah[:-1] + kulit_atas[:-1]

    pusat_x = sum(p[0] for p in poligon) / len(poligon)
    pusat_y = sum(p[1] for p in poligon) / len(poligon)

    poligon_lebar = []
    for px, py in poligon:
        dx = px - pusat_x
        dy = py - pusat_y
        jarak = math.sqrt(dx * dx + dy * dy)
        if jarak > 0:
            poligon_lebar.append((pusat_x + dx * padding, pusat_y + dy * padding))
        else:
            poligon_lebar.append((px, py))

    return poligon_lebar


def parse_teks_csv(teks_konten):
    baris_bersih = []
    pembaca = csv.reader(io.StringIO(teks_konten))
    for baris in pembaca:
        if baris and any(item.strip() != "" for item in baris):
            baris_bersih.append([item.strip() for item in baris])

    if not baris_bersih:
        return [], []

    # Cek apakah baris pertama adalah header (bukan angka / missing value)
    baris_pertama = baris_bersih[0]
    punya_header = False
    for sel in baris_pertama:
        if sel in ("?", "NA", "nan", "NaN"):
            continue
        try:
            float(sel)
        except ValueError:
            punya_header = True
            break

    if punya_header:
        nama_kolom = baris_pertama
        data_baris = baris_bersih[1:]
    else:
        jumlah_kol = len(baris_pertama)
        if jumlah_kol == len(KOLOM_DEFAULT):
            nama_kolom = KOLOM_DEFAULT[:]
        else:
            nama_kolom = [f"kolom_{i}" for i in range(jumlah_kol)]
        data_baris = baris_bersih

    # panjang baris = jumlah nama kolom
    n_kol = len(nama_kolom)
    semua_baris = [b[:n_kol] for b in data_baris if len(b) >= n_kol]
    return nama_kolom, semua_baris


# SIDEBAR: PILIH DATASET
st.sidebar.header("1. Pilih Dataset")
sumber_data = st.sidebar.radio(
    "Sumber Dataset:",
    ["Daftar Dataset Bawaan", "Upload File (.data / .csv)", "Ketik Path Manual"]
)

nama_kolom = KOLOM_DEFAULT[:]
semua_baris = []
label_dataset = ""

if sumber_data == "Daftar Dataset Bawaan":
    opsi_tersedia = [p for p in DAFTAR_DATASET_BAWAAN if os.path.exists(p)]
    if not opsi_tersedia:
        opsi_tersedia = DAFTAR_DATASET_BAWAAN
    path_pilih = st.sidebar.selectbox("Pilih Dataset:", opsi_tersedia, index=0)
    label_dataset = path_pilih
    try:
        with open(path_pilih, mode="r", encoding="utf-8") as f:
            nama_kolom, semua_baris = parse_teks_csv(f.read())
    except FileNotFoundError:
        st.error(f"File '{path_pilih}' tidak ditemukan. Cek posisi folder dataset kamu.")
        st.stop()

elif sumber_data == "Upload File (.data / .csv)":
    file_upload = st.sidebar.file_uploader("Upload file dataset:", type=["data", "csv", "txt"])
    if file_upload is None:
        st.info("Silakan upload file `.data` atau `.csv` di sidebar kiri.")
        st.stop()
    label_dataset = file_upload.name
    konten_teks = file_upload.getvalue().decode("utf-8", errors="replace")
    nama_kolom, semua_baris = parse_teks_csv(konten_teks)

else:
    path_manual = st.sidebar.text_input("Path File Dataset:", value="heart+disease/processed.cleveland.data")
    label_dataset = path_manual
    try:
        with open(path_manual, mode="r", encoding="utf-8") as f:
            nama_kolom, semua_baris = parse_teks_csv(f.read())
    except FileNotFoundError:
        st.error(f"File '{path_manual}' tidak ditemukan.")
        st.stop()

if not semua_baris:
    st.error("Dataset kosong atau format kolom tidak terbaca.")
    st.stop()

st.sidebar.header("2. Pemilihan 2 Fitur")
fitur_pilihan = [k for k in nama_kolom if k.lower() != "target"]
if len(fitur_pilihan) < 2:
    fitur_pilihan = nama_kolom[:]

default_x = fitur_pilihan.index("thalach") if "thalach" in fitur_pilihan else 0
default_y = fitur_pilihan.index("age") if "age" in fitur_pilihan else min(1, len(fitur_pilihan) - 1)

fitur_x = st.sidebar.selectbox("Sumbu X", fitur_pilihan, index=default_x)
fitur_y = st.sidebar.selectbox("Sumbu Y", fitur_pilihan, index=default_y)

st.sidebar.header("3. Parameter Fuzzy")
c = st.sidebar.slider("Jumlah Cluster (c)", min_value=2, max_value=5, value=3, step=1)
m = st.sidebar.slider("Bobot Fuzzy (m')", min_value=1.2, max_value=3.5, value=2.0, step=0.1)
tolerance = st.sidebar.selectbox("Toleransi Konvergensi", [0.05, 0.01, 0.001, 0.0001], index=1)
max_iter = st.sidebar.number_input("Maksimum Iterasi", min_value=10, max_value=300, value=150, step=10)
seed = st.sidebar.number_input("Random Seed U^(0)", min_value=0, max_value=9999, value=42, step=1)

st.sidebar.header("4. Tampilan")
tampilkan_pembatas = st.sidebar.checkbox("Tampilkan Polygon", value=True)
tampilkan_matriks_lengkap = st.sidebar.checkbox("Tampilkan Seluruh Data & Matriks", value=True)

if fitur_x == fitur_y:
    st.warning("Pilih dua fitur yang berbeda untuk sumbu X dan sumbu Y.")
    st.stop()


# LANGKAH 1: EKSTRAK DATA 2D
idx_x = nama_kolom.index(fitur_x)
idx_y = nama_kolom.index(fitur_y)

data = []
terbuang = 0
for baris in semua_baris:
    x_str = baris[idx_x]
    y_str = baris[idx_y]
    if x_str in ("?", "", "NA", "nan", "NaN") or y_str in ("?", "", "NA", "nan", "NaN"):
        terbuang += 1
        continue
    try:
        data.append([float(x_str), float(y_str)])
    except ValueError:
        terbuang += 1
        continue

n_dat = len(data)
n_fitur = 2

if n_dat < c:
    st.error("Jumlah data valid lebih sedikit daripada jumlah cluster (c).")
    st.stop()

# LANGKAH 2: INISIALISASI MATRIKS KEANGGOTAAN AWAL U^(0)
random.seed(seed)
u = [[0.0 for _ in range(n_dat)] for _ in range(c)]
for k in range(n_dat):
    pilih_c = random.randint(0, c - 1)
    u[pilih_c][k] = 0.999

u_awal = [baris[:] for baris in u]


# LANGKAH 3, 4, 5 & 6: ITERASI FCM SAMPAI KONVERGEN
iter_berhenti = max_iter
selisih_akhir = 0.0
riwayat_selisih = []
riwayat_iterasi = []

for iterasi in range(1, max_iter + 1):
    u_sebelumnya = [baris[:] for baris in u]

    # Langkah 3: Pusat cluster v
    v = []
    for i in range(c):
        penyebut = sum(u[i][k] ** m for k in range(n_dat))
        if penyebut == 0.0:
            penyebut = 1e-12
        pusat_i = []
        for j in range(n_fitur):
            pembilang = sum((u[i][k] ** m) * data[k][j] for k in range(n_dat))
            pusat_i.append(pembilang / penyebut)
        v.append(pusat_i)

    # Langkah 4: Jarak d
    d = [[0.0 for _ in range(n_dat)] for _ in range(c)]
    for i in range(c):
        for k in range(n_dat):
            jumlah_kuadrat = sum((data[k][j] - v[i][j]) ** 2 for j in range(n_fitur))
            d[i][k] = math.sqrt(jumlah_kuadrat)

    # Langkah 5: Update u
    pangkat = 2.0 / (m - 1.0)
    u = [[0.0 for _ in range(n_dat)] for _ in range(c)]
    for i in range(c):
        for k in range(n_dat):
            if d[i][k] == 0.0:
                u[i][k] = 1.0
                continue
            total_rasio = 0.0
            ada_nol = False
            for j in range(c):
                if d[j][k] == 0.0:
                    ada_nol = True
                    break
                total_rasio = total_rasio + ((d[i][k] / d[j][k]) ** pangkat)
            if ada_nol or math.isnan(total_rasio) or total_rasio == 0.0:
                u[i][k] = 0.0
            else:
                u[i][k] = 1.0 / total_rasio

    # Langkah 6: Cek toleransi
    selisih_maks = 0.0
    for i in range(c):
        for k in range(n_dat):
            beda = abs(u[i][k] - u_sebelumnya[i][k])
            if beda > selisih_maks:
                selisih_maks = beda

    urut_snap = sorted(range(len(v)), key=lambda idx: v[idx][0])
    riwayat_iterasi.append({
        "iterasi": iterasi,
        "selisih_maks": selisih_maks,
        "v": [v[idx][:] for idx in urut_snap],
        "d": [d[idx][:] for idx in urut_snap],
        "u": [u[idx][:] for idx in urut_snap],
    })

    selisih_akhir = selisih_maks
    riwayat_selisih.append(selisih_maks)
    if selisih_maks < tolerance:
        iter_berhenti = iterasi
        break

urutan = sorted(range(len(v)), key=lambda idx: v[idx][0])
v = [v[idx] for idx in urutan]
u = [u[idx] for idx in urutan]
d = [d[idx] for idx in urutan]

label_dominan = []
for k in range(n_dat):
    terbaik = 0
    for i in range(1, c):
        if u[i][k] > u[terbaik][k]:
            terbaik = i
    label_dominan.append(terbaik)

# TAMPILAN UTAMA
st.write(
    f"Dataset: **`{label_dataset}`** | "
    f"Konvergen pada iterasi ke-**{iter_berhenti}** | "
    f"Selisih maks U akhir: **{selisih_akhir:.6f}** | "
    f"Data valid: **{n_dat}** (terbuang: **{terbuang}**)"
)

tab1, tab2, tab3 = st.tabs([
    "Visualisasi Clustering & Pusat Cluster",
    "Eksplorasi Data & Fuzzy (Titik Batas)",
    "Matriks & Grafik Konvergensi"
])

with tab1:
    xs = [titik[0] for titik in data]
    ys = [titik[1] for titik in data]
    warna = ["red", "orange", "green", "purple", "brown"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))

    axes[0].scatter(xs, ys, color="tab:blue", s=35)
    axes[0].set_title("Data")
    axes[0].set_xlabel(fitur_x.capitalize())
    axes[0].set_ylabel(fitur_y.capitalize())
    axes[0].grid(True, alpha=0.7)

    for c_idx in range(c):
        cx = [data[k][0] for k in range(n_dat) if label_dominan[k] == c_idx]
        cy = [data[k][1] for k in range(n_dat) if label_dominan[k] == c_idx]
        w = warna[c_idx % len(warna)]

        axes[1].scatter(cx, cy, color=w, label=f"Cluster {c_idx} (n={len(cx)})", s=35, alpha=0.85, zorder=3)

        if tampilkan_pembatas and len(cx) >= 3:
            titik_poligon = buat_poligon_cluster(cx, cy, padding=1.06)
            pembatas = Polygon(
                titik_poligon,
                closed=True,
                fill=True,
                facecolor=w,
                alpha=0.14,
                edgecolor=w,
                linewidth=2.0,
                linestyle="--",
                zorder=2
            )
            axes[1].add_patch(pembatas)

    axes[1].scatter(
        [p[0] for p in v], [p[1] for p in v],
        color="crimson", marker="x", s=100, linewidths=2.2, label="Pusat Cluster", zorder=4
    )
    axes[1].set_title("Plot Fuzzy Clustering")
    axes[1].set_xlabel(fitur_x.capitalize())
    axes[1].set_ylabel(fitur_y.capitalize())
    axes[1].legend(loc="upper right", frameon=True, shadow=True)
    axes[1].grid(True, alpha=0.7)

    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Pusat Cluster Akhir (v)")
    tabel_pusat = []
    for idx, pusat in enumerate(v):
        jml_anggota = sum(1 for lbl in label_dominan if lbl == idx)
        tabel_pusat.append({
            "Cluster": f"Cluster {idx}",
            f"Pusat {fitur_x.capitalize()}": round(pusat[0], 4),
            f"Pusat {fitur_y.capitalize()}": round(pusat[1], 4),
            "Jumlah Anggota": jml_anggota
        })
    st.table(tabel_pusat)

with tab2:
    st.subheader("Statistik Dasar Fitur Terpilih")
    stat_list = []
    for f_idx, nama_f in [(0, fitur_x), (1, fitur_y)]:
        vals = [titik[f_idx] for titik in data]
        stat_list.append({
            "Fitur": nama_f,
            "Minimum": round(min(vals), 2),
            "Maksimum": round(max(vals), 2),
            "Rata-rata": round(sum(vals) / len(vals), 2)
        })
    st.table(stat_list)

    st.subheader("Tabel Derajat Keanggotaan Fuzzy (Titik di Perbatasan)")
    urutan_batas = sorted(range(n_dat), key=lambda k: max(u[i][k] for i in range(c)))
    tabel_batas = []
    for k in urutan_batas[:10]:
        baris_info = {
            "Indeks Data": k,
            fitur_x.capitalize(): data[k][0],
            fitur_y.capitalize(): data[k][1],
            "Cluster Dominan": f"Cluster {label_dominan[k]}"
        }
        for i in range(c):
            baris_info[f"u Cluster {i}"] = round(u[i][k], 4)
        tabel_batas.append(baris_info)
    st.table(tabel_batas)

with tab3:
    st.subheader("Grafik Penurunan Selisih Maksimum U per Iterasi")
    fig_conv, ax_conv = plt.subplots(figsize=(10, 3.5))
    ax_conv.plot(range(1, len(riwayat_selisih) + 1), riwayat_selisih, marker="o", color="tab:orange")
    ax_conv.axhline(y=tolerance, color="red", linestyle="--", label=f"Batas Toleransi ({tolerance})")
    ax_conv.set_xlabel("Iterasi")
    ax_conv.set_ylabel("Selisih Maks |U^(r+1) - U^(r)|")
    ax_conv.set_title("Konvergensi Fuzzy")
    ax_conv.legend()
    ax_conv.grid(True, alpha=0.6)
    plt.tight_layout()
    st.pyplot(fig_conv)

    if tampilkan_matriks_lengkap:
        # Bentuk matriks: c baris (cluster) x n kolom (data) + 1 baris keterangan
        def tampilkan_matriks(matriks, desimal=4, label="Condong ke", pilih=max):
            jml_c = len(matriks)
            isi = [[f"{nilai:.{desimal}f}" for nilai in baris] for baris in matriks]
            isi.append([
                f"Cluster {pilih(range(jml_c), key=lambda i: matriks[i][k])}"
                for k in range(n_dat)
            ])
            tabel = pd.DataFrame(
                isi,
                index=[f"Cluster {i}" for i in range(jml_c)] + [label],
                columns=[f"Data {k}" for k in range(n_dat)],
            )
            st.caption(f"Ukuran matriks: {jml_c} baris x {n_dat} kolom (+1 baris keterangan)")
            st.dataframe(tabel, use_container_width=True)

        st.subheader("Data")
        st.dataframe([
            {
                "Data": f"Data {k}",
                fitur_x.capitalize(): data[k][0],
                fitur_y.capitalize(): data[k][1],
            }
            for k in range(n_dat)
        ], use_container_width=True)

        st.subheader("Matriks U^(0) Awal")
        tampilkan_matriks(u_awal, 3)

        st.subheader("Matriks Jarak d Akhir")
        tampilkan_matriks(d, label="Terdekat ke", pilih=min)

        st.subheader("Matriks Keanggotaan U Akhir")
        tampilkan_matriks(u)

        if riwayat_iterasi:
            st.subheader("Inspeksi Matriks Keanggotaan U per Iterasi")
            pilihan_iter = st.selectbox(
                "Pilih Iterasi:",
                options=[item["iterasi"] for item in riwayat_iterasi],
                index=len(riwayat_iterasi) - 1,
            )
            snap = riwayat_iterasi[pilihan_iter - 1]
            st.caption(
                f"Iterasi ke-{snap['iterasi']} | "
                f"Selisih maks |U^(r+1) - U^(r)|: {snap['selisih_maks']:.6f}"
            )

            st.write("**Pusat Cluster (v) pada Iterasi Terpilih:**")
            st.table([
                {
                    "Cluster": f"Cluster {i}",
                    f"Pusat {fitur_x.capitalize()}": round(snap["v"][i][0], 4),
                    f"Pusat {fitur_y.capitalize()}": round(snap["v"][i][1], 4),
                }
                for i in range(c)
            ])

            st.write("**Matriks Keanggotaan U pada Iterasi Terpilih:**")
            tampilkan_matriks(snap["u"])