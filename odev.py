"""Manşet — tek dosya sürümü. Çalıştır: python manset_tek.py"""
from __future__ import annotations

import sys

try:
    import matplotlib  # noqa: F401
except ModuleNotFoundError:
    sys.exit(f'Matplotlib kurulu değil. Terminale şunu yazın:\n  "{sys.executable}" -m pip install matplotlib')

# ==================== tema ====================
from dataclasses import dataclass


@dataclass(frozen=True)
class Tema:
    zemin: str
    kart: str
    alan: str
    cizgi: str
    metin: str
    soluk: str
    vurgu: str
    ikincil: str
    vurgu_ustu: str
    geri: str          # odak modunda geri plana itilen veri
    seri: tuple


TEMALAR = {
    "Gece Baskısı": Tema("#121316", "#1B1D22", "#272A31", "#353942", "#F4F1EA", "#9CA3AF",
                         "#D4FF3A", "#FF6B45", "#121316", "#4A4F5A",
                         ("#D4FF3A", "#FF6B45", "#6FD3FF", "#C39BFF", "#FFC857", "#35C49A", "#F4F1EA", "#8D95A5")),
    "Somon Gazete": Tema("#FBEFE4", "#F4E2D2", "#FFF8F1", "#DCC5B1", "#231A16", "#75645A",
                         "#0B5D6B", "#B8381F", "#FFF8F1", "#CDB9A8",
                         ("#0B5D6B", "#B8381F", "#231A16", "#8A5A00", "#6B2D73", "#3F6B1F", "#1F4FA8", "#857468")),
    "Bordo & Buz": Tema("#270D16", "#35131F", "#481B2A", "#5C2A3B", "#EAF6FA", "#C3A3AD",
                        "#A8E1F0", "#F4A65C", "#270D16", "#6E3B4B",
                        ("#A8E1F0", "#F4A65C", "#E85D80", "#EAF6FA", "#5FA8C4", "#DCC57E", "#B891DC", "#7FC29B")),
}

# ==================== veri ====================
import csv
import io
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

ENCODINGS = ("Otomatik", "utf-8-sig", "cp1254", "latin-1", "utf-16")
DELIMITERS = {"Otomatik": None, "Virgül (,)": ",", "Noktalı virgül (;)": ";", "Sekme (\\t)": "\t"}
MISSING = {"", "-", "--", "na", "n/a", "nan", "null", "none", "yok"}
NUMERIC_RATIO = 0.6  # dolu hücrelerin en az bu kadarı sayıysa sütun "sayısal"


class CSVError(Exception):
    """Kullanıcıya doğrudan gösterilebilecek okuma hatası."""


@dataclass
class Dataset:
    path: Path
    encoding: str
    delimiter: str
    headers: list[str]
    rows: list[list[str]]
    numeric: dict[str, list[float | None]] = field(default_factory=dict)
    categorical: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def labels(self, column: str | None) -> list[str]:
        if column not in self.headers:
            return [str(i + 1) for i in range(len(self.rows))]
        i = self.headers.index(column)
        return [row[i] or "(boş)" for row in self.rows]


_DOT_THOUSANDS = re.compile(r"[+-]?[1-9]\d{0,2}(\.\d{3})+")
_COMMA_THOUSANDS = re.compile(r"[+-]?[1-9]\d{0,2}(,\d{3}){2,}")


def parse_number(text: str, decimal_comma: bool = True) -> float | None:
    """'12,5', '1.234,56', '1,234.56', '%45', '₺1.200' gibi değerleri çevirir.

    decimal_comma: '1.200' gibi belirsiz değerlerde noktanın binlik ayırıcı
    sayılıp sayılmayacağını belirler.
    """
    s = text.strip().replace("\u00a0", "").replace(" ", "")
    for symbol in ("%", "₺", "$", "€", "£", "TL"):
        s = s.replace(symbol, "")
    if s.lower() in MISSING:
        return None
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):          # 1.234,56
            s = s.replace(".", "").replace(",", ".")
        else:                                     # 1,234.56
            s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", "") if _COMMA_THOUSANDS.fullmatch(s) else s.replace(",", ".")
    elif _DOT_THOUSANDS.fullmatch(s) and (decimal_comma or s.count(".") > 1):
        s = s.replace(".", "")
    try:
        value = float(s)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _decode(raw: bytes, encoding: str) -> tuple[str, str]:
    if encoding != "Otomatik":
        try:
            return raw.decode(encoding), encoding
        except UnicodeError as exc:
            raise CSVError(f"Dosya '{encoding}' ile okunamadı. Başka bir encoding deneyin.") from exc
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "utf-16"
    for enc in ("utf-8-sig", "cp1254", "latin-1"):  # latin-1 her baytı çözer
        try:
            return raw.decode(enc), enc
        except UnicodeError:
            continue
    raise CSVError("Dosyanın karakter kodlaması çözülemedi.")


def _sniff_delimiter(text: str) -> str:
    """İlk satırlarda en tutarlı sütun sayısını veren ayırıcıyı seçer."""
    sample = [ln for ln in text.splitlines() if ln.strip()][:50]
    best, best_score = ",", (0.0, 0)
    for delim in (";", "\t", ","):
        widths = [len(r) for r in csv.reader(sample, delimiter=delim)]
        if not widths or widths[0] < 2:
            continue
        score = (sum(w == widths[0] for w in widths) / len(widths), widths[0])
        if score > best_score:
            best, best_score = delim, score
    return best


def _unique_headers(raw: list[str]) -> list[str]:
    result: list[str] = []
    for i, name in enumerate(raw):
        base = name.strip() or f"Sütun {i + 1}"
        candidate, n = base, 2
        while candidate in result:
            candidate, n = f"{base} ({n})", n + 1
        result.append(candidate)
    return result


def load_csv(path: str | Path, encoding: str = "Otomatik", delimiter: str | None = None) -> Dataset:
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise CSVError(f"Dosya açılamadı: {exc.strerror}") from exc
    text, used_encoding = _decode(raw, encoding)
    if "\x00" in text:
        raise CSVError("Dosya metin değil veya encoding yanlış (NUL karakteri bulundu).")
    delim = delimiter or _sniff_delimiter(text)

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delim)
    headers: list[str] = []
    rows: list[list[str]] = []
    warnings: list[str] = []
    empty = 0
    try:
        for record in reader:
            if not any(cell.strip() for cell in record):
                empty += 1
                continue
            cells = [c.strip() for c in record]
            if not headers:
                headers = _unique_headers(cells)
                continue
            line = reader.line_num
            if len(cells) < len(headers):
                warnings.append(f"Satır {line}: {len(headers) - len(cells)} eksik hücre boş kabul edildi.")
                cells += [""] * (len(headers) - len(cells))
            elif len(cells) > len(headers):
                if any(cells[len(headers):]):
                    warnings.append(f"Satır {line}: fazla sütun içeren bozuk satır atlandı.")
                    continue
                cells = cells[: len(headers)]
            rows.append(cells)
    except csv.Error as exc:
        raise CSVError(f"CSV ayrıştırılamadı (satır {reader.line_num}): {exc}") from exc

    if not rows:
        raise CSVError("Dosyada başlık satırı ve en az bir veri satırı bulunmalı.")
    if empty:
        warnings.append(f"{empty} boş satır atlandı.")

    data = Dataset(path, used_encoding, delim, headers, rows, warnings=warnings)
    for i, name in enumerate(headers):
        column = [row[i] for row in rows]
        # Sütunda virgüllü ondalık yoksa ve dosya ',' ayırıcılıysa '1.250' ondalıktır.
        decimal_comma = delim != "," or any(re.search(r"\d,\d{1,2}\b", c) for c in column)
        values = [parse_number(c, decimal_comma) for c in column]
        filled = sum(c.lower() not in MISSING for c in column)
        ok = sum(v is not None for v in values)
        if filled and ok / filled >= NUMERIC_RATIO:
            data.numeric[name] = values
            bad = [c for c, v in zip(column, values) if v is None and c.lower() not in MISSING]
            if bad:
                data.warnings.append(f"'{name}': {len(bad)} sayısal olmayan değer yok sayıldı (ör. '{bad[0]}').")
            if len(column) > ok + len(bad):
                data.warnings.append(f"'{name}': {len(column) - ok - len(bad)} eksik değer.")
        else:
            data.categorical.append(name)
    return data

# ==================== analiz ====================
import re
from dataclasses import dataclass

AYLAR = ("oca", "şub", "mar", "nis", "may", "haz", "tem", "ağu", "eyl", "eki", "kas", "ara",
         "jan", "feb", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
ORAN_IPUCU = ("%", "oran", "yüzde", "ortalama", "sıcaklık", "puan", "endeks", "fiyat")


def bicim(v: float) -> str:
    """Türkçe sayı biçimi: 1.234,5"""
    s = f"{v:,.2f}".rstrip("0").rstrip(".")
    return s.translate(str.maketrans({",": ".", ".": ","}))


def kucult(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def zaman_mi(sutun: str | None, etiketler: list[str]) -> bool:
    if not etiketler:
        return False
    tarih = re.compile(r"(19|20)\d\d([-./]\d{1,2}){0,2}|\d{1,2}[-./]\d{1,2}[-./](19|20)\d\d|[QÇ][1-4].*")
    ay = lambda e: kucult(e).split()[0][:3] in AYLAR and len(e.split()[0]) <= 8
    uyan = sum(bool(tarih.fullmatch(e.strip())) or ay(e) for e in etiketler if e.strip())
    ad = kucult(sutun or "")
    return uyan / len(etiketler) >= 0.8 or ad in ("ay", "yıl", "tarih", "hafta", "gün", "dönem", "çeyrek")


def toplanabilir(ad: str) -> bool:
    """Yüzde, ortalama, fiyat gibi sütunları toplamak anlamsızdır."""
    return not any(k in kucult(ad) for k in ORAN_IPUCU)


@dataclass
class Ozet:
    manset: str
    kartlar: list  # (başlık, değer, açıklama)


def ozetle(ad: str, etiketler: list[str], degerler: list, zaman: bool) -> Ozet:
    cift = [(e, v) for e, v in zip(etiketler, degerler) if v is not None]
    if not cift:
        return Ozet(f"{ad}: gösterilecek değer yok", [])
    enb = max(cift, key=lambda c: c[1])
    enk = min(cift, key=lambda c: c[1])
    toplam = sum(v for _, v in cift)
    ort = toplam / len(cift)
    ekle = toplanabilir(ad)
    kartlar = [("TOPLAM", bicim(toplam), f"{len(cift)} kayıt") if ekle else
               ("KAYIT", str(len(cift)), "toplam alınmaz"),
               ("ORTALAMA", bicim(ort), ad),
               ("EN YÜKSEK", bicim(enb[1]), enb[0]),
               ("EN DÜŞÜK", bicim(enk[1]), enk[0])]
    ilk, son = cift[0], cift[-1]
    if zaman and len(cift) > 1 and ilk[1] > 0:
        d = (son[1] - ilk[1]) / ilk[1] * 100
        yon = "arttı" if d > 0 else "azaldı" if d < 0 else "değişmedi"
        oran = f" %{bicim(round(abs(d), 1))}" if d else ""
        manset = f"{ad}: {ilk[0]} → {son[0]} arasında{oran} {yon}"
    elif ekle and toplam > 0 and enk[1] >= 0 and len(cift) > 1:
        manset = f"{enb[0]}, toplamın %{bicim(round(enb[1] / toplam * 100, 1))} payıyla önde"
    else:
        manset = f"En yüksek {ad}: {enb[0]} ({bicim(enb[1])})"
    return Ozet(manset, kartlar)


def oner(etiketler: list[str], seriler: dict, zaman: bool) -> tuple[str, str]:
    """(grafik türü, gerekçe) döndürür."""
    if zaman:
        return "Çizgi", "X ekseni zaman sırası taşıyor; değişimi en iyi çizgi gösterir."
    if len(seriler) == 1:
        ad, d = next(iter(seriler.items()))
        if len(etiketler) <= 6 and toplanabilir(ad) and all(v is not None and v > 0 for v in d):
            return "Donut", "Az sayıda pozitif parça bir bütünü oluşturuyor."
    if len(etiketler) > 7 or max(map(len, etiketler), default=0) > 10:
        return "Yatay", "Çok sayıda veya uzun etiket yatayda rahat okunur."
    return "Sütun", "Az sayıda kategoriyi karşılaştırmak için en net biçim."


def sirala(etiketler: list, seriler: dict, sirali: bool, ilk_n: int):
    """İlk seriye göre büyükten küçüğe sıralar ve istenirse ilk N kaydı tutar."""
    idx = list(range(len(etiketler)))
    if (sirali or ilk_n) and seriler:
        d = next(iter(seriler.values()))
        buyuk = sorted(idx, key=lambda i: (d[i] is None, -(d[i] or 0)))
        if ilk_n:
            buyuk = buyuk[:ilk_n]
        idx = buyuk if sirali else sorted(buyuk)
    return [etiketler[i] for i in idx], {k: [v[i] for i in idx] for k, v in seriler.items()}

# ==================== grafik ====================
import textwrap

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter


TURLER = ("Sütun", "Yatay", "Yığılmış", "Çizgi", "Pasta", "Donut")


class GrafikHatasi(Exception):
    pass


def ciz(fig: Figure, tur, etiketler, seriler, tema, baslik, alt, odak=True, ortalama=False, degerler=True):
    """Figürü çizer; kullanıcıya gösterilecek notları döndürür."""
    if not seriler or not etiketler:
        raise GrafikHatasi("En az bir sayısal sütun seçin.")
    fig.clear()
    fig.set_facecolor(tema.zemin)
    gen, yuk = fig.get_size_inches() * 72
    ax = fig.add_subplot(111)
    ax.set_facecolor(tema.zemin)
    satirlar = textwrap.wrap(baslik, max(24, int(gen / 11))) or [""]
    satirlar = satirlar[:2]
    ust = 34 + 24 * len(satirlar) + 40
    notlar = []

    if tur in ("Pasta", "Donut"):
        notlar = _pasta(ax, tur == "Donut", etiketler, seriler, tema, degerler)
        fig.subplots_adjust(left=0.02, right=0.60, top=1 - (ust - 10) / yuk, bottom=0.03)
    else:
        yatay = tur == "Yatay"
        if tur == "Çizgi":
            _cizgi(ax, etiketler, seriler, tema, degerler)
        else:
            notlar = _sutun(ax, tur, etiketler, seriler, tema, odak, degerler)
        _eksen(ax, etiketler, tema, yatay)
        if ortalama and len(seriler) == 1 and tur != "Yığılmış":
            gecerli = [v for v in next(iter(seriler.values())) if v is not None]
            if gecerli:
                o = sum(gecerli) / len(gecerli)
                (ax.axvline if yatay else ax.axhline)(o, color=tema.ikincil, ls=(0, (4, 3)), lw=1.4,
                                                      label=f"Ortalama {bicim(o)}")
        if ax.get_legend_handles_labels()[0] and (len(seriler) > 1 or ortalama):
            lg = ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncols=4, frameon=False, fontsize=9)
            for t in lg.get_texts():
                t.set_color(tema.metin)
                t.set_parse_math(False)
        sol = min(0.3, (max(map(len, _kisa(etiketler))) * 6 + 20) / gen) if yatay else 60 / gen
        fig.subplots_adjust(left=sol, right=0.96, top=1 - (ust + 10) / yuk, bottom=(35 if yatay else 62) / yuk)

    fig.add_artist(Rectangle((0.035, 1 - 18 / yuk), 34 / gen, 5 / yuk, transform=fig.transFigure, color=tema.vurgu))
    for i, s in enumerate(satirlar):
        fig.text(0.035, 1 - (28 + 24 * i) / yuk, s, va="top", color=tema.metin, fontsize=18,
                 fontweight="bold", parse_math=False)
    fig.text(0.035, 1 - (34 + 24 * len(satirlar)) / yuk, alt, va="top", color=tema.soluk,
             fontsize=10, parse_math=False)
    return notlar


def _kisa(etiketler):
    return [e if len(e) <= 18 else e[:17] + "…" for e in etiketler]


def _eksen(ax, etiketler, tema, yatay):
    adim = len(etiketler) // 25 + 1
    konum = range(0, len(etiketler), adim)
    adlar = [_kisa(etiketler)[i] for i in konum]
    if yatay:
        ax.set_yticks(konum, adlar, parse_math=False)
        ax.invert_yaxis()
    else:
        egik = len(adlar) > 7 or max(map(len, adlar)) > 10
        ax.set_xticks(konum, adlar, rotation=30 if egik else 0, ha="right" if egik else "center", parse_math=False)
    for ad, s in ax.spines.items():
        s.set_visible(ad == ("left" if yatay else "bottom"))
        s.set_color(tema.cizgi)
    ax.tick_params(colors=tema.soluk, labelsize=9, length=0, pad=6)
    deger_ekseni = ax.xaxis if yatay else ax.yaxis
    deger_ekseni.set_major_formatter(FuncFormatter(lambda v, _: bicim(v)))
    ax.grid(axis="x" if yatay else "y", color=tema.cizgi, lw=0.7)
    ax.set_axisbelow(True)
    ax.margins(**({"x": 0.12} if yatay else {"y": 0.12}))


def _sutun(ax, tur, etiketler, seriler, tema, odak, degerler):
    yatay, yigin = tur == "Yatay", tur == "Yığılmış"
    n, k = len(etiketler), len(seriler)
    en = 0.76 if yigin else 0.76 / k
    arti, eksi = [0.0] * n, [0.0] * n
    for s, (ad, ham) in enumerate(seriler.items()):
        d = [v or 0.0 for v in ham]
        x = [i + (0 if yigin else (s - (k - 1) / 2) * en) for i in range(n)]
        taban = [0.0] * n
        if yigin:
            taban = [arti[i] if v >= 0 else eksi[i] for i, v in enumerate(d)]
            for i, v in enumerate(d):
                (arti if v >= 0 else eksi)[i] += v
        renk = tema.seri[s % len(tema.seri)]
        if odak and k == 1:  # yalnızca en yüksek değer renkli, diğerleri geride
            tepe = max((v for v in ham if v is not None), default=None)
            renk = [tema.vurgu if v == tepe else tema.geri for v in ham]
        cubuk = (ax.barh if yatay else ax.bar)(x, d, en * 0.92, color=renk, label=ad,
                                               **{"left" if yatay else "bottom": taban})
        if degerler and n * k <= 36:
            ax.bar_label(cubuk, labels=[bicim(v) if v is not None else "" for v in ham], fontsize=8,
                         label_type="center" if yigin else "edge", padding=0 if yigin else 3,
                         color=tema.vurgu_ustu if yigin else tema.metin)
    return ["Kalabalık olmasın diye değer etiketleri gizlendi."] if degerler and n * k > 36 else []


def _cizgi(ax, etiketler, seriler, tema, degerler):
    for s, (ad, ham) in enumerate(seriler.items()):
        d = [float("nan") if v is None else v for v in ham]
        renk = tema.seri[s % len(tema.seri)]
        ax.plot(range(len(d)), d, color=renk, lw=2.6, label=ad, marker="osD^"[s % 4], ms=6,
                mec=tema.zemin, mew=1.3, ls=("-", "--", ":", "-.")[s // len(tema.seri) % 4])
        if len(seriler) == 1:
            ax.fill_between(range(len(d)), d, color=renk, alpha=0.10)
            if degerler and len(d) <= 16:
                for i, v in enumerate(d):
                    if v == v:
                        ax.annotate(bicim(v), (i, v), (0, 9), textcoords="offset points",
                                    ha="center", color=tema.metin, fontsize=8)


def _pasta(ax, donut, etiketler, seriler, tema, degerler):
    ad, ham = next(iter(seriler.items()))
    toplamlar = {}
    for e, v in zip(etiketler, ham):
        if v is not None and v > 0:
            toplamlar[e] = toplamlar.get(e, 0) + v
    if not toplamlar:
        raise GrafikHatasi("Pasta için pozitif değer bulunamadı.")
    atilan = sum(v is None or v <= 0 for v in ham)
    parca = sorted(toplamlar.items(), key=lambda p: -p[1])
    notlar = [f"{atilan} boş/sıfır/negatif değer dışarıda bırakıldı."] if atilan else []
    if len(parca) > 7:
        notlar.append(f"{len(parca) - 6} küçük dilim 'Diğer' oldu.")
        parca = parca[:6] + [("Diğer", sum(v for _, v in parca[6:]))]
    if len(seriler) > 1:
        notlar.append(f"Pasta tek sütun çizer: {ad}.")
    if not toplanabilir(ad):
        notlar.append("Dikkat: bu sütun oran/ortalama gibi görünüyor; pasta yanıltıcı olabilir.")
    toplam = sum(v for _, v in parca)
    teker = {"edgecolor": tema.zemin, "linewidth": 2.5}
    if donut:
        teker["width"] = 0.4
    dilim, _ = ax.pie([v for _, v in parca], colors=tema.seri[:len(parca)], startangle=90,
                      counterclock=False, wedgeprops=teker)
    ax.set_aspect("equal")
    if donut:
        ax.text(0, 0.05, bicim(toplam), ha="center", va="center", color=tema.metin, fontsize=19, fontweight="bold")
        ax.text(0, -0.17, "TOPLAM", ha="center", color=tema.soluk, fontsize=8)
    yazi = [f"{e}   %{bicim(round(v / toplam * 100, 1))}" + (f"   ({bicim(v)})" if degerler else "")
            for e, v in parca]
    lg = ax.legend(dilim, yazi, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=10)
    for t in lg.get_texts():
        t.set_color(tema.metin)
        t.set_parse_math(False)
    return notlar

# ==================== arayuz ====================
import threading
import tkinter as tk
from pathlib import Path
from queue import Empty, Queue
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure


ORNEKLER = Path(__file__).resolve().parent / "ornek_veri"
YAZI = "Segoe UI"


class Uygulama(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Manşet — CSV Grafik Stüdyosu")
        self.geometry("1280x800")
        self.minsize(1040, 660)
        if self.tk.call("tk", "windowingsystem") == "win32":
            self.state("zoomed")
        self.veri = None
        self.kuyruk = Queue()
        self.istek = 0
        self.gorunen = ([], {})
        self.bekleyen = None
        self.tema_adi = tk.StringVar(value="Gece Baskısı")
        self.tur = tk.StringVar(value="Sütun")
        self.x = tk.StringVar()
        self.baslik = tk.StringVar()
        self.ilk_n = tk.StringVar(value="Tümü")
        self.sirali = tk.BooleanVar()
        self.odak = tk.BooleanVar(value=True)
        self.ortalama = tk.BooleanVar()
        self.degerler = tk.BooleanVar(value=True)
        self.oneri = tk.StringVar(value="Veri yüklenince öneri burada görünür.")
        self.durum = tk.StringVar(value="Hazır. CSV açın veya örnek veriyle deneyin.")
        self._kur()
        self.boya()
        self.bind("<Control-o>", lambda e: self.dosya_sec())
        self.bind("<Control-s>", lambda e: self.disa_aktar())

    # ---------------- kurulum
    def _kur(self):
        ust = ttk.Frame(self, style="Kart.TFrame", padding=(16, 10))
        ust.pack(side="top", fill="x")
        ttk.Label(ust, text="MANŞET", style="Marka.TLabel").pack(side="left")
        ttk.Label(ust, text="veriden başlığa", style="Not.TLabel").pack(side="left", padx=10)
        ttk.Button(ust, text="Dışa aktar", style="Vurgu.TButton", command=self.disa_aktar).pack(side="right")
        ttk.Button(ust, text="CSV aç", command=self.dosya_sec).pack(side="right", padx=8)
        ttk.Button(ust, text="Örnek: aylık", command=lambda: self.yukle(ORNEKLER / "aylik_ziyaret.csv")).pack(side="right")
        ttk.Button(ust, text="Örnek: bölge", command=lambda: self.yukle(ORNEKLER / "bolge_satis.csv")).pack(side="right", padx=8)
        tema_kutu = ttk.Combobox(ust, textvariable=self.tema_adi, values=list(TEMALAR), state="readonly", width=16)
        tema_kutu.pack(side="right")
        tema_kutu.bind("<<ComboboxSelected>>", lambda e: self.boya())

        ttk.Label(self, textvariable=self.durum, style="Durum.TLabel", padding=(14, 5)).pack(side="bottom", fill="x")

        yan = ttk.Frame(self, style="Kart.TFrame", padding=14, width=270)
        yan.pack(side="left", fill="y")
        yan.pack_propagate(False)

        def bas(metin):
            ttk.Label(yan, text=metin, style="Bas.TLabel").pack(anchor="w", pady=(10, 4))

        bas("GRAFİK")
        izgara = ttk.Frame(yan, style="Kart.TFrame")
        izgara.pack(fill="x")
        for i, t in enumerate(TURLER):
            ttk.Radiobutton(izgara, text=t, value=t, variable=self.tur, style="Sec.Toolbutton",
                            command=self.ciz).grid(row=i // 3, column=i % 3, sticky="ew", padx=1, pady=1)
            izgara.columnconfigure(i % 3, weight=1)
        ttk.Label(yan, textvariable=self.oneri, style="Not.TLabel", wraplength=235).pack(anchor="w", pady=5)
        ttk.Button(yan, text="Öneriyi uygula", command=self.oneriyi_uygula).pack(fill="x")
        bas("KATEGORİ (X)")
        self.x_kutu = ttk.Combobox(yan, textvariable=self.x, state="readonly")
        self.x_kutu.pack(fill="x")
        self.x_kutu.bind("<<ComboboxSelected>>", lambda e: self.ciz())
        bas("DEĞERLER (çoklu seçim)")
        self.liste = tk.Listbox(yan, selectmode="multiple", height=4, exportselection=False, borderwidth=0)
        self.liste.pack(fill="x")
        self.liste.bind("<<ListboxSelect>>", lambda e: self.ciz())
        bas("BAŞLIK (boşsa otomatik)")
        giris = ttk.Entry(yan, textvariable=self.baslik)
        giris.pack(fill="x")
        for olay in ("<Return>", "<FocusOut>"):
            giris.bind(olay, lambda e: self.ciz())
        bas("DÜZEN")
        for metin, deg in (("Büyükten küçüğe sırala", self.sirali), ("En yükseği vurgula", self.odak),
                           ("Ortalama çizgisi", self.ortalama), ("Değer etiketleri", self.degerler)):
            ttk.Checkbutton(yan, text=metin, variable=deg, command=self.ciz).pack(anchor="w")
        satir = ttk.Frame(yan, style="Kart.TFrame")
        satir.pack(fill="x", pady=6)
        ttk.Label(satir, text="Gösterilecek ilk N", style="Not.TLabel").pack(side="left")
        n = ttk.Combobox(satir, textvariable=self.ilk_n, values=("Tümü", "3", "5", "10", "20"),
                         state="readonly", width=6)
        n.pack(side="right")
        n.bind("<<ComboboxSelected>>", lambda e: self.ciz())

        orta = ttk.Frame(self, padding=(10, 8))
        orta.pack(side="left", fill="both", expand=True)
        kartlar = ttk.Frame(orta)
        kartlar.pack(fill="x", pady=(0, 8))
        self.kartlar = []
        for i in range(4):
            k = ttk.Frame(kartlar, style="Kart.TFrame", padding=(12, 8))
            k.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0))
            kartlar.columnconfigure(i, weight=1, uniform="kart")
            etiketler = (ttk.Label(k, text="—", style="Bas.TLabel"), ttk.Label(k, text="—", style="Sayi.TLabel"),
                         ttk.Label(k, text=" ", style="Not.TLabel"))
            for e in etiketler:
                e.pack(anchor="w")
            self.kartlar.append(etiketler)
        sekmeler = ttk.Notebook(orta)
        sekmeler.pack(fill="both", expand=True)
        g = ttk.Frame(sekmeler)
        t = ttk.Frame(sekmeler)
        r = ttk.Frame(sekmeler)
        sekmeler.add(g, text="Grafik")
        sekmeler.add(t, text="Veri tablosu")
        sekmeler.add(r, text="Veri karnesi")
        self.figur = Figure(dpi=100)
        self.tuval = FigureCanvasTkAgg(self.figur, master=g)
        self.arac = NavigationToolbar2Tk(self.tuval, g, pack_toolbar=False)
        self.arac.pack(side="bottom", fill="x")
        self.tuval.get_tk_widget().pack(fill="both", expand=True)
        self.tuval.mpl_connect("resize_event", self._boyut)
        self.tablo = ttk.Treeview(t, show="headings")
        yatay = ttk.Scrollbar(t, orient="horizontal", command=self.tablo.xview)
        dikey = ttk.Scrollbar(t, orient="vertical", command=self.tablo.yview)
        self.tablo.configure(xscrollcommand=yatay.set, yscrollcommand=dikey.set)
        yatay.pack(side="bottom", fill="x")
        dikey.pack(side="right", fill="y")
        self.tablo.pack(fill="both", expand=True)
        self.rapor = tk.Text(r, wrap="word", borderwidth=0, padx=18, pady=14)
        self.rapor.pack(fill="both", expand=True)
        self.rapor.configure(state="disabled")

    def boya(self):
        t = TEMALAR[self.tema_adi.get()]
        s = ttk.Style(self)
        s.theme_use("clam")
        self.configure(bg=t.zemin)
        s.configure(".", background=t.kart, foreground=t.metin, font=(YAZI, 10), bordercolor=t.cizgi,
                    lightcolor=t.kart, darkcolor=t.kart, troughcolor=t.zemin, focuscolor=t.vurgu)
        s.configure("TFrame", background=t.zemin)
        s.configure("Kart.TFrame", background=t.kart)
        s.configure("Marka.TLabel", font=(YAZI, 18, "bold"), foreground=t.vurgu)
        s.configure("Bas.TLabel", font=(YAZI, 8, "bold"), foreground=t.soluk)
        s.configure("Not.TLabel", font=(YAZI, 9), foreground=t.soluk)
        s.configure("Sayi.TLabel", font=(YAZI, 17, "bold"))
        s.configure("Durum.TLabel", background=t.kart, foreground=t.soluk, font=(YAZI, 9))
        s.configure("TButton", background=t.alan, borderwidth=0, padding=6)
        s.map("TButton", background=[("active", t.cizgi)])
        s.configure("Vurgu.TButton", background=t.vurgu, foreground=t.vurgu_ustu, font=(YAZI, 10, "bold"))
        s.map("Vurgu.TButton", background=[("active", t.metin)])
        s.configure("Sec.Toolbutton", background=t.alan, padding=6, anchor="center", font=(YAZI, 9))
        s.map("Sec.Toolbutton", background=[("selected", t.vurgu), ("active", t.cizgi)],
              foreground=[("selected", t.vurgu_ustu)])
        for ad in ("TCombobox", "TEntry"):
            s.configure(ad, fieldbackground=t.alan, foreground=t.metin, background=t.alan,
                        arrowcolor=t.vurgu, insertcolor=t.metin, padding=4)
        s.map("TCombobox", fieldbackground=[("readonly", t.alan)], foreground=[("readonly", t.metin)])
        s.configure("TCheckbutton", indicatorbackground=t.alan, indicatorforeground=t.vurgu_ustu)
        s.map("TCheckbutton", background=[("active", t.kart)], indicatorbackground=[("selected", t.vurgu)])
        s.configure("TNotebook", background=t.zemin, borderwidth=0)
        s.configure("TNotebook.Tab", background=t.zemin, foreground=t.soluk, padding=(14, 6))
        s.map("TNotebook.Tab", background=[("selected", t.alan)], foreground=[("selected", t.metin)])
        s.configure("Treeview", background=t.zemin, fieldbackground=t.zemin, foreground=t.metin, rowheight=26)
        s.configure("Treeview.Heading", background=t.alan, foreground=t.metin, font=(YAZI, 9, "bold"))
        s.map("Treeview", background=[("selected", t.vurgu)], foreground=[("selected", t.vurgu_ustu)])
        self.liste.configure(bg=t.alan, fg=t.metin, selectbackground=t.vurgu, selectforeground=t.vurgu_ustu,
                             highlightthickness=0, font=(YAZI, 10))
        self.rapor.configure(bg=t.zemin, fg=t.metin, font=(YAZI, 11))
        self.tuval.get_tk_widget().configure(bg=t.zemin, highlightthickness=0)
        self.ciz()

    # ---------------- veri
    def dosya_sec(self):
        yol = filedialog.askopenfilename(filetypes=[("CSV", "*.csv *.tsv *.txt"), ("Tümü", "*.*")])
        if yol:
            self.yukle(Path(yol))

    def yukle(self, yol):
        self.istek += 1
        no = self.istek
        self.durum.set(f"Okunuyor: {yol.name}…")

        def is_parcacigi():
            try:
                self.kuyruk.put((no, load_csv(yol), None))
            except CSVError as h:
                self.kuyruk.put((no, None, str(h)))
            except Exception as h:
                self.kuyruk.put((no, None, f"Beklenmeyen hata: {h}"))

        threading.Thread(target=is_parcacigi, daemon=True).start()
        self.after(40, self._bekle)

    def _bekle(self):
        try:
            no, veri, hata = self.kuyruk.get_nowait()
        except Empty:
            self.after(40, self._bekle)
            return
        if no != self.istek:
            return
        if hata:
            self.durum.set(hata)
            messagebox.showerror("CSV okunamadı", hata)
            return
        self.veri = veri
        self.x_kutu.configure(values=veri.headers)
        self.x.set(veri.categorical[0] if veri.categorical else veri.headers[0])
        self.baslik.set("")
        self.ilk_n.set("Tümü")
        self.liste.delete(0, "end")
        adaylar = [a for a in veri.numeric if a != self.x.get()]
        for ad in adaylar:
            self.liste.insert("end", ad)
        if adaylar:
            self.liste.selection_set(0)
        self.sirali.set(False)
        self._tablo_doldur()
        self._karne_yaz()
        _, _, etiketler, seriler, zaman = self._secim()
        if seriler:
            self.tur.set(oner(etiketler, seriler, zaman)[0])
        self.ciz()

    def _tablo_doldur(self):
        self.tablo.delete(*self.tablo.get_children())
        kimlik = [f"s{i}" for i in range(len(self.veri.headers))]
        self.tablo.configure(columns=kimlik)
        for k, ad in zip(kimlik, self.veri.headers):
            self.tablo.heading(k, text=ad)
            self.tablo.column(k, width=150, minwidth=90)
        for satir in self.veri.rows[:1000]:
            self.tablo.insert("", "end", values=satir)

    def _karne_yaz(self):
        v = self.veri
        satirlar = [f"{v.path.name}", "",
                    f"{len(v.rows)} satır, {len(v.headers)} sütun · {v.encoding} · ayırıcı {v.delimiter!r}", ""]
        for i, ad in enumerate(v.headers):
            dolu = sum(bool(r[i]) for r in v.rows)
            if ad in v.numeric:
                dolu = sum(d is not None for d in v.numeric[ad])
            tip = "sayısal" if ad in v.numeric else "metin"
            satirlar.append(f"{ad}  —  {tip}, doluluk %{round(dolu / len(v.rows) * 100)}")
        satirlar += ["", "UYARILAR"] + (v.warnings[:100] or ["Sorun bulunmadı."])
        if len(v.rows) > 1000:
            satirlar.append("Tablo ilk 1000 satırı gösterir; grafik tümünü kullanır.")
        self.rapor.configure(state="normal")
        self.rapor.delete("1.0", "end")
        self.rapor.insert("1.0", "\n".join(satirlar))
        self.rapor.configure(state="disabled")

    # ---------------- çizim
    def _secim(self):
        """(x adı, y adları, etiketler, seriler, zaman serisi mi)"""
        x = self.x.get()
        ys = [self.liste.get(i) for i in self.liste.curselection()]
        etiketler = self.veri.labels(x)
        seriler = {a: self.veri.numeric[a] for a in ys}
        return x, ys, etiketler, seriler, zaman_mi(x, etiketler)

    def oneriyi_uygula(self):
        if self.veri:
            _, _, etiketler, seriler, zaman = self._secim()
            if seriler:
                self.tur.set(oner(etiketler, seriler, zaman)[0])
                self.ciz()

    def ciz(self):
        t = TEMALAR[self.tema_adi.get()]
        notlar = []
        try:
            if not self.veri:
                raise GrafikHatasi("CSV açın veya örnek veriyi deneyin.")
            x, ys, etiketler, seriler, zaman = self._secim()
            if not seriler:
                raise GrafikHatasi("En az bir sayısal sütun seçin.")
            ozet = ozetle(ys[0], etiketler, seriler[ys[0]], zaman)
            for kart, veri in zip(self.kartlar, ozet.kartlar + [("—", "—", " ")] * (4 - len(ozet.kartlar))):
                for etiket, metin in zip(kart, veri):
                    etiket.configure(text=metin)
            self.oneri.set("Öneri: {} — {}".format(*oner(etiketler, seriler, zaman)))
            n = 0 if self.ilk_n.get() == "Tümü" else int(self.ilk_n.get())
            sirali = self.sirali.get()
            if zaman and self.tur.get() == "Çizgi" and (sirali or n):
                sirali, n = False, 0
                notlar.append("Zaman sırası korunsun diye sıralama/ilk N uygulanmadı.")
            self.gorunen = sirala(etiketler, seriler, sirali, n)
            pasta = self.tur.get() in ("Pasta", "Donut")
            alt = f"{', '.join(ys[:1] if pasta else ys)}  ·  {x}" + (f"  ·  ilk {n} kayıt" if n else "")
            if len(ys) > 1 and not pasta:
                alt += f"  ·  başlık {ys[0]} sütununa göre"
            notlar += ciz(self.figur, self.tur.get(), *self.gorunen, t, self.baslik.get().strip() or ozet.manset,
                          alt, self.odak.get(), self.ortalama.get(), self.degerler.get())
            self.durum.set("  |  ".join([f"{self.veri.path.name}: {len(self.veri.rows)} satır, "
                                         f"{len(self.veri.warnings)} uyarı"] + notlar))
        except GrafikHatasi as h:
            self.figur.clear()
            self.figur.set_facecolor(t.zemin)
            self.figur.text(0.5, 0.5, str(h), ha="center", color=t.soluk, fontsize=13)
            for kart in self.kartlar:
                for etiket, metin in zip(kart, ("—", "—", " ")):
                    etiket.configure(text=metin)
        self.arac.update()
        self.tuval.draw_idle()

    def _boyut(self, _olay):
        if self.bekleyen:
            self.after_cancel(self.bekleyen)
        self.bekleyen = self.after(150, self.ciz)

    def disa_aktar(self):
        if not self.veri or not self.liste.curselection():
            messagebox.showinfo("Dışa aktar", "Önce bir grafik oluşturun.")
            return
        yol = filedialog.asksaveasfilename(defaultextension=".png", initialfile="manset.png",
                                           filetypes=[("PNG", "*.png"), ("SVG", "*.svg"), ("PDF", "*.pdf")])
        if not yol:
            return
        try:
            self.figur.savefig(yol, dpi=300, facecolor=self.figur.get_facecolor())
            self.durum.set(f"Kaydedildi: {yol}")
        except (OSError, ValueError) as h:
            messagebox.showerror("Kaydedilemedi", str(h))


if __name__ == "__main__":
    Uygulama().mainloop()
