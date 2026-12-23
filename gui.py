import csv, io, json, sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import pandas as pd
from predictor import Predictor, number
from tools import metrics

STUDENTS = "Ameer Al-Saedi"
SCHOOL = "Bilgisayar Mühendisliği, Mühendislik Fakültesi, Bolu Abant İzzet Baysal Üniversitesi"
CONTACT = "233405116@ogrenci.ibu.edu.tr"

NAVY, BLUE, BG, CARD, INK, MUTED = "#141f4d", "#2b47a8", "#eef1f8", "#ffffff", "#182033", "#66708a"
GOLD, RED, GREY, LINE = "#c78a00", "#c0394b", "#7a8194", "#d9deea"
FONT = "Segoe UI"

if sys.platform == "win32":
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(1)

model = Predictor()
R = json.load(open("results.json"))
films = model.films
low, high = films.revenue[films.label == "flop"].max(), films.revenue[films.label == "hit"].min()
pc = lambda v: f"%{100 * v:.1f}".replace(".", ",")

root = tk.Tk()
root.title("Hit mi, Flop mu?")
S = lambda v: int(v * root.winfo_fpixels("1i") / 96)
root.geometry(f"{S(1180)}x{S(760)}")
root.configure(bg=BG)
style = ttk.Style()
style.theme_use("clam")
style.configure("Treeview", rowheight=S(28), font=(FONT, 10), borderwidth=0)
style.configure("Treeview.Heading", font=(FONT, 10, "bold"), background=BG, relief="flat")

side = tk.Frame(root, bg=NAVY, width=S(210))
side.pack(side="left", fill="y")
side.pack_propagate(False)
tk.Label(side, text="Hit mi,\nFlop mu?", bg=NAVY, fg="white", font=(FONT, 22, "bold"), justify="left").pack(anchor="w", padx=S(20), pady=S(24))
main = tk.Frame(root, bg=BG)
main.pack(side="left", fill="both", expand=True)
pages, buttons, current = {}, {}, []

def show(name):
    for n, (outer, canvas) in pages.items():
        outer.pack_forget()
        buttons[n].config(bg=BLUE if n == name else NAVY)
    pages[name][0].pack(fill="both", expand=True)
    current[:] = [pages[name][1]]

def page(name):
    outer = tk.Frame(main, bg=BG)
    canvas = tk.Canvas(outer, bg=BG, highlightthickness=0)
    bar = ttk.Scrollbar(outer, command=canvas.yview)
    body = tk.Frame(canvas, bg=BG, padx=S(24), pady=S(12))
    win = canvas.create_window(0, 0, window=body, anchor="nw")
    body.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.bind("<Configure>", lambda e: canvas.itemconfig(win, width=e.width))
    canvas.configure(yscrollcommand=bar.set)
    bar.pack(side="right", fill="y")
    canvas.pack(fill="both", expand=True)
    pages[name] = (outer, canvas)
    buttons[name] = tk.Button(side, text=name, command=lambda: show(name), bg=NAVY, fg="white", activebackground=BLUE,
                              activeforeground="white", relief="flat", anchor="w", font=(FONT, 12), padx=S(20), pady=S(8), cursor="hand2")
    buttons[name].pack(fill="x")
    return body

root.bind_all("<MouseWheel>", lambda e: current[0].yview_scroll(-e.delta // 120, "units"))

def card(parent, title=None, text=None, **pack):
    f = tk.Frame(parent, bg=CARD, padx=S(18), pady=S(14), highlightthickness=1, highlightbackground=LINE)
    f.pack(**({"fill": "x", "pady": S(6)} | pack))
    if title:
        tk.Label(f, text=title, bg=CARD, fg=BLUE, font=(FONT, 13, "bold")).pack(anchor="w")
    if text:
        lab = tk.Label(f, text=text, bg=CARD, fg=INK, font=(FONT, 11), justify="left", anchor="w")
        lab.pack(fill="x")
        lab.bind("<Configure>", lambda e: lab.config(wraplength=e.width - S(8)))
    return f

def heading(parent, text, sub=""):
    tk.Label(parent, text=text, bg=BG, fg=INK, font=(FONT, 20, "bold")).pack(anchor="w")
    if sub:
        tk.Label(parent, text=sub, bg=BG, fg=MUTED, font=(FONT, 10), justify="left").pack(anchor="w")

def chart(parent, title, w=640, h=260):
    c = tk.Canvas(card(parent, title), width=S(w), height=S(h), bg=CARD, highlightthickness=0)
    c.pack()
    return c

def text(c, x, y, t, color=INK, size=10, **kw):
    c.create_text(S(x), S(y), text=t, fill=color, font=(FONT, size), **kw)

def line(c, pts, **kw):
    c.create_line(*[S(v) for v in pts], **kw)

# ---- Genel bakış ----
p = page("Genel bakış")
heading(p, "YSA ile film gişesi sınıflandırması", f"{STUDENTS}\n{SCHOOL}  |  {CONTACT}")
row = tk.Frame(p, bg=BG)
row.pack(fill="x", pady=S(8))
for value, label in [(pc(R["test"]["neural_net"]["F1"]), "Test F1"), (f'{R["test"]["neural_net"]["MCC"]:.3f}', "Test MCC"),
                     (pc(R["sure_accuracy"]), f'Emin olduğunda doğruluk\n(filmlerin {pc(R["sure_share"])} kadarı)'),
                     (f"{len(films):,}".replace(",", "."), "Temizlenmiş film")]:
    f = card(row, side="left", expand=True, fill="both", padx=S(4))
    tk.Label(f, text=value, bg=CARD, fg=NAVY, font=(FONT, 24, "bold")).pack()
    tk.Label(f, text=label, bg=CARD, fg=MUTED, font=(FONT, 10)).pack()
card(p, "Giriş", "Yapay sinir ağları (YSA), ağırlıklarını geri yayılım ile güncelleyerek girdiden çıktıya bir eşleme öğrenir [1]. Bu projede, vizyon öncesinde bilinen bilgilerle bir filmin net bir gişe başarısı (hit) mı yoksa başarısızlığı (flop) mı olacağını tahmin ediyoruz.")
card(p, "Amaç", "Tek gizli katmanlı bir YSA'yı PyTorch ile sıfırdan kurmak, nöron sayısının (1-32) etkisini ölçmek, lojistik regresyonla karşılaştırmak ve dışarıdan yüklenen yeni verilerle canlı tahmin yapmak. Yalnız doğruluğa değil F1 ve MCC ölçütlerine bakılmıştır.")
card(p, "Proje koşulları", "Hazır eğitilmiş model kullanılmadı. Ağ, tablo veri seti üzerinde PyTorch ile kuruldu. Ölçütler ve veri bölme kodu elle yazıldı. Arayüz yeni veriyle canlı tahmin yapar.")

# ---- Tahmin ----
p = page("Tahmin")
heading(p, "Tek film tahmini", "Yalnız bütçe zorunludur. Türleri ve isimleri veri setindeki gibi (İngilizce) yazın.")
form = card(p)
grid = tk.Frame(form, bg=CARD)
grid.pack(fill="x")
grid.columnconfigure((0, 1), weight=1)
entries = {}
for i, (key, label) in enumerate([("title", "Film adı"), ("budget", "Bütçe (USD)"), ("runtime", "Süre (dakika)"),
        ("release_date", "Vizyon tarihi (YYYY-AA-GG)"), ("genres", "Türler (Action, Drama)"), ("original_language", "Dil (en, tr, fr)"),
        ("production_countries", "Yapım ülkesi"), ("director", "Yönetmen"), ("actors", "Başrol oyuncuları"),
        ("production_companies", "Yapım şirketleri"), ("collection", "Film serisi")]):
    cell = tk.Frame(grid, bg=CARD)
    cell.grid(row=i // 2, column=i % 2, sticky="ew", padx=S(6), pady=S(3))
    tk.Label(cell, text=label, bg=CARD, fg=MUTED, font=(FONT, 9)).pack(anchor="w")
    entries[key] = tk.Entry(cell, font=(FONT, 11), relief="flat", bg=BG, highlightthickness=1, highlightbackground=LINE, highlightcolor=BLUE)
    entries[key].pack(fill="x", ipady=S(3))
sequel = tk.BooleanVar()
tk.Checkbutton(form, text="Devam filmi", variable=sequel, bg=CARD, font=(FONT, 10)).pack(anchor="w")

def button(parent, label, command):
    tk.Button(parent, text=label, command=command, bg=BLUE, fg="white", activebackground=NAVY, activeforeground="white",
              relief="flat", font=(FONT, 11, "bold"), padx=S(22), pady=S(6), cursor="hand2").pack(anchor="w", pady=S(6))

def predict_one():
    film = {k: e.get() for k, e in entries.items()}
    film["keywords"] = "sequel" if sequel.get() else ""
    _, prob, decision, warn = model.predict([film])[0]
    gauge.delete("all")
    if prob is None:
        return text(gauge, 320, 60, "Tahmin için bütçe girin.", RED, 13)
    color = {"HIT": GOLD, "FLOP": RED}.get(decision, GREY)
    lim = model.limit
    for a, b, c in [(0, 1 - lim, "#f1d3d8"), (1 - lim, lim, "#e3e6ee"), (lim, 1, "#f6e6bd")]:
        gauge.create_rectangle(S(20 + 600 * a), S(62), S(20 + 600 * b), S(86), fill=c, width=0)
    x = 20 + 600 * prob
    line(gauge, (x, 54, x, 94), fill=color, width=S(5))
    text(gauge, 320, 26, f"{decision}   hit olasılığı {pc(prob)}", color, 20)
    for tx, t in [(20, "flop"), (320, "belirsiz"), (620, "hit")]:
        text(gauge, tx, 106, t, MUTED)
    text(gauge, 320, 130, warn, RED, 9, width=S(600))

button(form, "Tahmin et", predict_one)
gauge = chart(p, "Sonuç", h=150)

BASE = "title budget runtime release_date genres original_language production_countries director actors production_companies collection".split()
ORDERS = {10: BASE[:10], 11: BASE,
          16: "id title release_date revenue runtime budget original_language genres keywords production_companies production_countries director actors collection label split".split(),
          24: "id title vote_average vote_count status release_date revenue runtime adult backdrop_path budget homepage imdb_id original_language original_title overview popularity poster_path tagline genres production_companies production_countries spoken_languages keywords".split()}

def paste_line():
    rows = [r for r in csv.reader(io.StringIO(pasted.get("1.0", "end").strip()), skipinitialspace=True) if r]
    header = [h.strip().lower() for h in rows[0]] if rows else []
    if "budget" in header and len(rows) > 1:
        names, values = header, rows[1]
    else:
        values = rows[0] if rows else []
        names = ORDERS.get(len(values))
    if not names or len(names) != len(values):
        return messagebox.showerror("Satır okunamadı", "10, 11, 16 veya 24 sütunlu bir satır ya da başlık satırı ile birlikte bir satır yapıştırın.")
    film = dict(zip(names, values))
    for key, entry in entries.items():
        entry.delete(0, "end")
        entry.insert(0, film.get(key, ""))
    sequel.set("sequel" in film.get("keywords", ""))
    predict_one()

paste = card(p, "CSV satırı yapıştır (başlık satırı isteğe bağlı)", before=form)
pasted = tk.Text(paste, height=3, font=(FONT, 10), relief="flat", bg=BG, highlightthickness=1, highlightbackground=LINE)
pasted.pack(fill="x", pady=S(6))
button(paste, "Doldur ve tahmin et", paste_line)

# ---- Toplu tahmin ----
p = page("Toplu tahmin")
heading(p, "CSV ile toplu tahmin", "'budget' sütunu zorunlu. 'revenue' sütunu varsa F1 ve MCC de hesaplanır.")
box = card(p)
info = tk.Label(box, text="Henüz dosya yüklenmedi.", bg=CARD, fg=INK, font=(FONT, 11))

def load_csv():
    path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
    if not path:
        return
    try:
        data = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig", dtype=str)
        data.columns = data.columns.str.strip().str.lower()
        if "budget" not in data:
            raise ValueError("CSV dosyasında 'budget' sütunu yok.")
        results = model.predict(data.to_dict("records"))
    except Exception as error:
        return messagebox.showerror("Dosya okunamadı", str(error))
    table.delete(*table.get_children())
    true, pred = [], []
    revenues = data["revenue"] if "revenue" in data else [None] * len(data)
    for (title, prob, decision, warn), revenue in zip(results, revenues):
        revenue = number(revenue)
        table.insert("", "end", values=(title, "-" if prob is None else pc(prob), decision, warn), tags=(decision,))
        if prob is not None and revenue > 0 and (revenue <= low or revenue >= high):
            true.append(int(revenue >= high))
            pred.append(int(prob >= 0.5))
    summary = f"{len(results)} film tahmin edildi."
    if true:
        m = metrics(np.array(true), np.array(pred))
        summary += f"  Gerçek geliri net hit/flop olan {len(true)} filmde F1 {pc(m['F1'])}, MCC {m['MCC']:.3f}"
    info.config(text=summary)

button(box, "CSV seç", load_csv)
info.pack(anchor="w")
table = ttk.Treeview(card(p), columns=("t", "p", "d", "w"), show="headings", height=14)
for key, label, width in [("t", "Film", 240), ("p", "Olasılık", 90), ("d", "Tahmin", 90), ("w", "Uyarı", 320)]:
    table.heading(key, text=label)
    table.column(key, width=S(width))
for tag, color in [("HIT", GOLD), ("FLOP", RED), ("BELİRSİZ", GREY)]:
    table.tag_configure(tag, foreground=color)
table.pack(fill="x")

# ---- Yöntem ----
p = page("Yöntem")
heading(p, "Veri ve yöntem")
card(p, "Veri", f'Kaggle TMDB veri setleri [3], [4]. 1970-2025, bütçe ve gelir en az 10.000 USD, süre 60-240 dk, tekrarsız {len(films)} film. Flop: gelir en çok {low:,.0f} USD (alt üçte bir). Hit: en az {high:,.0f} USD (üst üçte bir). Ortadaki üçte bir eğitim ve testte kullanılmadı.')
card(p, "Ön işleme", f'{R["features"]} özellik: bütçe (log), süre, tarih, tür, dil, ülke ve yönetmen, oyuncu, şirket, serinin yalnız önceki filmlerinden hesaplanan geçmişi. Standartlaştırma yalnız eğitim verisinden. Devam filmi bilgisi sonradan eklenebilen anahtar kelimelerden gelir.')
card(p, "Model ve deneyler", f'ReLU gizli katman, sigmoid çıkış, ikili çapraz entropi, Adam (0,01), ağırlık azaltma 0,01, erken durdurma. 1, 2, 4, 8, 16, 32 nöron; 5 katlı tabakalı çapraz doğrulama, 10 tekrar. {R["train_n"]} eğitim, {R["test_n"]} test filmi. "Belirsiz": güven {pc(model.limit)} altında.')
c = chart(p, f'Ağ mimarisi: {R["features"]} giriş, {R["best"]} gizli nöron, 1 çıkış (şematik)', h=240)
layers = [(100, 8), (320, min(R["best"], 10)), (540, 1)]
pts = [[(x, 120 + (i - (n - 1) / 2) * 22) for i in range(n)] for x, n in layers]
for a, b in zip(pts, pts[1:]):
    for u in a:
        for v in b:
            line(c, (*u, *v), fill=LINE)
for layer, color in zip(pts, [CARD, BLUE, GOLD]):
    for x, y in layer:
        c.create_oval(S(x - 8), S(y - 8), S(x + 8), S(y + 8), fill=color, outline=BLUE)

# ---- Bulgular ----
p = page("Bulgular")
heading(p, "Bulgular")
t = ttk.Treeview(card(p, "Model karşılaştırması"), columns=("m", "cv", "f", "pr", "re", "mcc", "a"), show="headings", height=2)
for key, label in zip(t["columns"], ["Model", "Çapraz doğrulama F1", "Test F1", "Precision", "Recall", "Test MCC", "Test doğruluk"]):
    t.heading(key, text=label)
    t.column(key, width=S(175) if key == "cv" else S(105), anchor="center")
for name, key, cvkey in [(f'YSA ({R["best"]} nöron)', "neural_net", str(R["best"])), ("Lojistik regresyon", "logistic", "logistic")]:
    m, (mean, std) = R["test"][key], R["cv"][cvkey]["F1"]
    t.insert("", "end", values=(name, f"{pc(mean)} ± {100 * std:.1f}", pc(m["F1"]), pc(m["precision"]), pc(m["recall"]), f'{m["MCC"]:.3f}', pc(m["accuracy"])))
t.pack(fill="x")

c = chart(p, "Nöron sayısına göre F1 (ortalama ± std), kesikli çizgi lojistik regresyon")
sizes = [k for k in R["cv"] if k != "logistic"]
vals = [R["cv"][k]["F1"] for k in sizes]
lo, hi = min(m - s for m, s in vals) - .005, max(m + s for m, s in vals) + .005
Y = lambda v: 220 - 200 * (v - lo) / (hi - lo)
for v in (lo, (lo + hi) / 2, hi):
    text(c, 30, Y(v), pc(v), MUTED, 9)
base = Y(R["cv"]["logistic"]["F1"][0])
line(c, (60, base, 620, base), fill=GOLD, dash=(5, 3), width=S(2))
for i, (k, (m, s)) in enumerate(zip(sizes, vals)):
    x = 90 + i * 100
    line(c, (x, Y(m - s), x, Y(m + s)), fill=BLUE, width=S(2))
    c.create_oval(S(x - 5), S(Y(m) - 5), S(x + 5), S(Y(m) + 5), fill=BLUE, width=0)
    text(c, x, 240, f"{k} nöron", MUTED, 9)

c = chart(p, "Karışıklık matrisi (test)", h=200)
cm = R["confusion"]
for i, name in enumerate(["flop", "hit"]):
    text(c, 170, 70 + 70 * i, f"gerçek {name}")
    text(c, 280 + 140 * i, 20, f"tahmin {name}")
    for j in range(2):
        x, y = 210 + 140 * j, 35 + 70 * i
        c.create_rectangle(S(x), S(y), S(x + 138), S(y + 68), fill=BLUE if i == j else "#dfe5f6", width=0)
        text(c, x + 69, y + 34, str(cm[i][j]), "white" if i == j else INK, 18)

c = chart(p, "Kayıp eğrisi: eğitim (mavi), doğrulama (sarı)")
curve = np.array(R["curve"])
for col, color in [(0, BLUE), (1, GOLD)]:
    pts = [v for i, loss in enumerate(curve[:, col]) for v in (40 + 580 * i / (len(curve) - 1), 230 - 210 * loss / curve.max())]
    line(c, pts, fill=color, width=S(2))
text(c, 330, 248, f"epoch (0-{len(curve)})", MUTED, 9)

# ---- Tartışma ve sonuç ----
p = page("Tartışma ve sonuç")
heading(p, "Tartışma, sonuç ve kaynaklar")
mid = R["middle"]
diff = 100 * (R["test"]["neural_net"]["F1"] - R["test"]["logistic"]["F1"])
card(p, "Tartışma", f'YSA ile lojistik regresyonun test F1 farkı {diff:+.1f} puandır; bu veride basit bir model de benzer sonuç verir. Orta gelirli filmlerin {pc(mid["uncertain"])} kadarı "belirsiz", {pc(mid["hit"])} kadarı hit, {pc(mid["flop"])} kadarı flop denildi. Orta grup dışarıda bırakıldığı için başarı her filme genellenemez.')
card(p, "Sonuç", f'YSA test F1 {pc(R["test"]["neural_net"]["F1"])}. 2022 öncesiyle eğitilip sonrasında denendiğinde F1 {pc(R["newer_films"]["F1"])}. Güncel oyuncu ve yönetmen verisi eksik olduğundan yeni filmlerde tahmin daha az bilgiye dayanır.')
card(p, "Kaynaklar", "[1] D. E. Rumelhart, G. E. Hinton, R. J. Williams, Learning representations by back-propagating errors, Nature 323, 533-536, 1986.\n[2] A. Paszke ve ark., PyTorch: An imperative style, high-performance deep learning library, NeurIPS 32, 2019.\n[3] Kaggle, TMDB Movies Dataset.\n[4] Kaggle, The Movies Dataset.")

show("Genel bakış")
root.mainloop()
