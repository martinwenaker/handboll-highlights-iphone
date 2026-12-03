
import cv2
import numpy as np
import pandas as pd
import random
import json
import joblib
import re
import shutil
import subprocess
from pathlib import Path
from collections import Counter

from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# INSTÄLLNINGAR
# ============================================================

# Programmets huvudkatalog (normalt C:\HandbollAI)
BAS_MAPP = Path(__file__).resolve().parent
MAPP = BAS_MAPP / "Handboll_OCR"

DATA_MAPP = MAPP / "traningsdata"
SIFFER_MAPP = DATA_MAPP / "siffror"
HALVLEK_MAPP = DATA_MAPP / "halvlek"

MODELL_MAPP = MAPP / "modell"

INSTALLNINGAR = MODELL_MAPP / "installningar.json"
SIFFER_MODELL = MODELL_MAPP / "siffermodell.joblib"
HALVLEK_MODELL = MODELL_MAPP / "halvlekmodell.joblib"

MIN_EXEMPEL = 3
MAX_EXEMPEL = 4

ANTAL_BILDER = 40
INTERVALL = 5
MAX_TID = 31 * 60
HALVLEKSLANGD_MINUTER = None  # Sätts alltid från aktiv matchprofil i initiera_profiler()
PROFIL_VISNINGSNAMN = "Standardprofil"
PROFIL_NAMN = "Standardprofil"

SIFFERBREDD = 32
SIFFERHOJD = 48


# ============================================================
# SKAPA MAPPAR
# ============================================================

def skapa_mappar():

    for mapp in [
        MAPP,
        DATA_MAPP,
        SIFFER_MAPP,
        HALVLEK_MAPP,
        MODELL_MAPP
    ]:
        mapp.mkdir(parents=True, exist_ok=True)

    for siffra in range(10):
        (SIFFER_MAPP / str(siffra)).mkdir(
            parents=True,
            exist_ok=True
        )

    for halvlek in [1, 2]:
        (HALVLEK_MAPP / str(halvlek)).mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# FILVÄLJARE
# ============================================================

def valj_fil(rubrik, tillatna_andelser, standard=None):
    """Visa numrerade filer under programmets katalog och låt användaren välja."""

    tillatna_andelser = {ext.lower() for ext in tillatna_andelser}
    filer = sorted(
        [
            fil for fil in BAS_MAPP.rglob("*")
            if fil.is_file()
            and fil.suffix.lower() in tillatna_andelser
            and not any(delmapp.startswith("temp_") for delmapp in fil.parts)
        ],
        key=lambda fil: str(fil.relative_to(BAS_MAPP)).lower()
    )

    standard_path = Path(standard).resolve() if standard else None

    print(f"\n{rubrik}")
    print(f"Katalog: {BAS_MAPP}")

    if not filer:
        print("Hittade inga filer av rätt typ i katalogen.")
    else:
        for nummer, fil in enumerate(filer, start=1):
            markering = " [standard]" if standard_path and fil.resolve() == standard_path else ""
            try:
                visningsnamn = str(fil.relative_to(BAS_MAPP))
            except ValueError:
                visningsnamn = str(fil)
            print(f"{nummer}. {visningsnamn}{markering}")

    if standard:
        print("\nTryck ENTER för standardfilen.")
    print("Skriv M för att ange en sökväg manuellt eller 0 för att avbryta.")

    while True:
        val = input("\nVälj filnummer: ").strip()

        if not val and standard:
            if Path(standard).is_file():
                return str(Path(standard).resolve())
            print("Standardfilen finns inte. Välj en fil i listan eller ange sökväg manuellt.")
            continue

        if val == "0":
            return None

        if val.lower() == "m":
            manuell = input("Ange fullständig sökväg: ").strip().strip('"')
            if Path(manuell).is_file():
                return str(Path(manuell).resolve())
            print("Hittar inte filen. Försök igen.")
            continue

        if val.isdigit() and 1 <= int(val) <= len(filer):
            return str(filer[int(val) - 1].resolve())

        print("Ogiltigt val. Ange ett nummer i listan, M eller 0.")


# ============================================================
# VIDEO
# ============================================================

def oppna_video():

    fil = valj_fil(
        "Välj videofil:",
        {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".wmv"}
    )

    if not fil:
        print("Ingen videofil vald.")
        return None, None

    cap = cv2.VideoCapture(fil)

    if not cap.isOpened():
        print("Kunde inte öppna videofilen.")
        return None, None

    fps = cap.get(cv2.CAP_PROP_FPS)
    antal_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps <= 0 or antal_frames <= 0:
        print("Kunde inte läsa videons egenskaper.")
        cap.release()
        return None, None

    bredd = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    hojd = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    info = {
        "fps": fps,
        "antal_frames": antal_frames,
        "langd": antal_frames / fps,
        "bredd": bredd,
        "hojd": hojd
    }

    print(
        f"\nVideo: {bredd} x {hojd}, "
        f"{info['langd']:.1f} sekunder"
    )

    return cap, info


def hamta_frame(cap, sekund, fps):

    cap.set(
        cv2.CAP_PROP_POS_MSEC,
        sekund * 1000
    )

    ret, frame = cap.read()

    if not ret:
        return None

    return frame


# ============================================================
# MARKERA BILDOMRÅDEN
# ============================================================

def markera_omraden(frame):

    print("\nNu markerar vi bildområdena.")
    print("Dra en ruta runt varje siffra.")
    print("Tryck ENTER efter varje markering.\n")

    namn = [
        "Minuter - första siffran",
        "Minuter - andra siffran",
        "Sekunder - första siffran",
        "Sekunder - andra siffran",
        "Halvlekssiffran"
    ]

    rois = {}

    for i, namntext in enumerate(namn):

        print(f"Markera: {namntext}")

        roi = cv2.selectROI(
            namntext,
            frame,
            showCrosshair=True,
            fromCenter=False
        )

        cv2.destroyAllWindows()

        x, y, w, h = map(int, roi)

        if w <= 0 or h <= 0:
            raise RuntimeError(
                f"Ogiltig markering: {namntext}"
            )

        rois[str(i)] = [x, y, w, h]

    return rois


def hamta_eller_skapa_installningar(frame):

    if INSTALLNINGAR.exists():

        with open(
            INSTALLNINGAR,
            "r",
            encoding="utf-8"
        ) as f:
            data = json.load(f)

        if (
            data["bredd"] == frame.shape[1]
            and data["hojd"] == frame.shape[0]
        ):

            svar = input(
                "\nAnvänd tidigare bildmarkeringar? (j/n): "
            ).strip().lower()

            if svar == "j":
                return data["rois"]

    rois = markera_omraden(frame)

    data = {
        "bredd": frame.shape[1],
        "hojd": frame.shape[0],
        "rois": rois
    }

    with open(
        INSTALLNINGAR,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(data, f, indent=4)

    return rois


# ============================================================
# KLIPP UT SIFFROR
# ============================================================

def klipp(frame, roi):

    x, y, w, h = roi

    return frame[y:y+h, x:x+w]


def forbered_siffra(bild):

    if bild is None or bild.size == 0:
        raise ValueError("Tom bildruta.")

    gra = cv2.cvtColor(
        bild,
        cv2.COLOR_BGR2GRAY
    )

    gra = cv2.resize(
        gra,
        (SIFFERBREDD, SIFFERHOJD),
        interpolation=cv2.INTER_CUBIC
    )

    return gra


def skapa_hog(bild):

    hog = cv2.HOGDescriptor(
        (32, 48),
        (16, 16),
        (8, 8),
        (8, 8),
        9
    )

    return hog.compute(bild).flatten()


# ============================================================
# VISA BILD FÖR MANUELL INMATNING
# ============================================================

def visa_exempel(frame, rois):

    bilder = []

    for i in range(4):

        crop = klipp(
            frame,
            rois[str(i)]
        )

        gra = forbered_siffra(crop)

        stor = cv2.resize(
            gra,
            (128, 192),
            interpolation=cv2.INTER_NEAREST
        )

        bilder.append(stor)

    klockbild = cv2.hconcat(bilder)

    halvlek_crop = klipp(
        frame,
        rois["4"]
    )

    halvlek_gra = forbered_siffra(
        halvlek_crop
    )

    halvlek_stor = cv2.resize(
        halvlek_gra,
        (128, 192),
        interpolation=cv2.INTER_NEAREST
    )

    kombinerad = np.hstack([
        klockbild,
        np.zeros((192, 20), dtype=np.uint8),
        halvlek_stor
    ])

    cv2.imshow(
        "Matchklocka | Halvlek",
        kombinerad
    )

    print(
        "\nTryck på valfri tangent i bildfönstret "
        "för att fortsätta."
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ============================================================
# INMATNING OCH VALIDERING
# ============================================================

def las_tid():

    while True:

        tid = input(
            "Ange matchtid (fyra siffror, t.ex. 1456): "
        ).strip()

        if not re.fullmatch(r"\d{4}", tid):
            print("Ange exakt fyra siffror.")
            continue

        minuter = int(tid[:2])
        sekunder = int(tid[2:])

        if sekunder >= 60:
            print("Sekunderna kan inte vara 60 eller mer.")
            continue

        if minuter * 60 + sekunder > MAX_TID:
            print("Matchtiden får inte överstiga 31:00.")
            continue

        return tid


def las_halvlek():

    while True:

        svar = input(
            "Ange halvlek (1 eller 2): "
        ).strip()

        if svar in ["1", "2"]:
            return svar

        print("Ange 1 eller 2.")


# ============================================================
# RÄKNA TRÄNINGSEXEMPEL
# ============================================================

def rakna_exempel(mapp):

    antal = {}

    for klass in range(10):

        filer = list(
            (mapp / str(klass)).glob("*.png")
        )

        antal[str(klass)] = len(filer)

    return antal


def visa_status():

    antal = rakna_exempel(SIFFER_MAPP)

    print("\n========== TRÄNINGSSTATUS ==========")

    for siffra in range(10):

        n = antal[str(siffra)]

        status = (
            "KLAR"
            if n >= MIN_EXEMPEL
            else "SAKNAS"
        )

        print(
            f"Siffra {siffra}: "
            f"{n} exempel – {status}"
        )

    print("\nHalvlek:")

    for halvlek in [1, 2]:

        n = len(
            list(
                (HALVLEK_MAPP / str(halvlek)).glob("*.png")
            )
        )

        print(
            f"Halvlek {halvlek}: {n} exempel"
        )

    print("====================================")


def alla_siffror_klara():

    antal = rakna_exempel(SIFFER_MAPP)

    return all(
        antal[str(s)] >= MIN_EXEMPEL
        for s in range(10)
    )


def halvlek_klara():

    return all(
        len(
            list(
                (HALVLEK_MAPP / str(h)).glob("*.png")
            )
        ) >= MIN_EXEMPEL
        for h in [1, 2]
    )


# ============================================================
# SPARA TRÄNINGSBILDER
# ============================================================

def spara_bild(bild, mapp, max_exempel):

    befintliga = list(mapp.glob("*.png"))

    if len(befintliga) >= max_exempel:
        return

    fil = mapp / f"exempel_{len(befintliga)+1:03d}.png"

    cv2.imwrite(str(fil), bild)


# ============================================================
# SAMLA TRÄNINGSDATA
# ============================================================

def samla_traningsdata():

    skapa_mappar()

    cap, info = oppna_video()

    if cap is None:
        return

    startbild = hamta_frame(
        cap,
        min(10, info["langd"] - 1),
        info["fps"]
    )

    if startbild is None:
        print("Kunde inte läsa startbilden.")
        cap.release()
        return

    rois = hamta_eller_skapa_installningar(
        startbild
    )

    visa_status()

    print(
        "\nProgrammet kommer att ta upp till "
        f"{ANTAL_BILDER} slumpmässiga bilder."
    )

    tider = list(
        range(
            0,
            max(1, int(info["langd"])),
            INTERVALL
        )
    )

    antal = min(
        ANTAL_BILDER,
        len(tider)
    )

    valda = sorted(
        random.sample(tider, antal)
    )

    for nummer, sekund in enumerate(valda, 1):

        if alla_siffror_klara() and halvlek_klara():
            print(
                "\nAlla tecken har tillräckligt med exempel!"
            )
            break

        frame = hamta_frame(
            cap,
            sekund,
            info["fps"]
        )

        if frame is None:
            continue

        print("\n--------------------------------")
        print(
            f"Bild {nummer} av {antal} "
            f"(filmsekund {sekund})"
        )
        print("--------------------------------")

        visa_exempel(frame, rois)

        tid = las_tid()
        halvlek = las_halvlek()

        # Spara de fyra siffrorna.
        for position in range(4):

            siffra = tid[position]

            crop = klipp(
                frame,
                rois[str(position)]
            )

            gra = forbered_siffra(crop)

            spara_bild(
                gra,
                SIFFER_MAPP / siffra,
                MAX_EXEMPEL
            )

        # Spara halvlekssiffran.
        halvlek_crop = klipp(
            frame,
            rois["4"]
        )

        halvlek_gra = forbered_siffra(
            halvlek_crop
        )

        spara_bild(
            halvlek_gra,
            HALVLEK_MAPP / halvlek,
            MAX_EXEMPEL
        )

        visa_status()

    cap.release()
    cv2.destroyAllWindows()

    print("\nInsamlingen är klar.")
    visa_status()


# ============================================================
# LÄS IN TRÄNINGSBILDER
# ============================================================

def las_traningsbilder(mapp):

    X = []
    y = []

    for klass in range(10):

        filer = list(
            (mapp / str(klass)).glob("*.png")
        )

        for fil in filer:

            bild = cv2.imread(
                str(fil),
                cv2.IMREAD_GRAYSCALE
            )

            if bild is None:
                continue

            bild = cv2.resize(
                bild,
                (SIFFERBREDD, SIFFERHOJD)
            )

            X.append(skapa_hog(bild))
            y.append(klass)

    return np.array(X), np.array(y)


def las_halvlekstraning():

    X = []
    y = []

    for klass in [1, 2]:

        filer = list(
            (HALVLEK_MAPP / str(klass)).glob("*.png")
        )

        for fil in filer:

            bild = cv2.imread(
                str(fil),
                cv2.IMREAD_GRAYSCALE
            )

            if bild is None:
                continue

            bild = cv2.resize(
                bild,
                (SIFFERBREDD, SIFFERHOJD)
            )

            X.append(skapa_hog(bild))
            y.append(klass)

    return np.array(X), np.array(y)


# ============================================================
# TRÄNA OCH SPARA MODELLER
# ============================================================

def trana_modeller():

    skapa_mappar()

    if not alla_siffror_klara():
        print(
            "\nAlla siffror måste ha minst "
            f"{MIN_EXEMPEL} exempel."
        )
        visa_status()
        return

    if not halvlek_klara():
        print(
            "\nHalvlek 1 och 2 måste ha minst "
            f"{MIN_EXEMPEL} exempel vardera."
        )
        visa_status()
        return

    print("\nLäser in träningsbilder...")

    X, y = las_traningsbilder(
        SIFFER_MAPP
    )

    Xh, yh = las_halvlekstraning()

    if len(X) == 0 or len(Xh) == 0:
        print("Träningsmaterial saknas.")
        return

    print(f"Antal sifferbilder: {len(X)}")
    print(f"Antal halvleksbilder: {len(Xh)}")

    print("\nTränar siffermodellen...")

    modell = make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            C=10,
            gamma="scale"
        )
    )

    modell.fit(X, y)

    joblib.dump(
        modell,
        SIFFER_MODELL
    )

    print("Siffermodellen sparad.")

    print("\nTränar halvleksmodellen...")

    halvlek_modell = make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            C=10,
            gamma="scale"
        )
    )

    halvlek_modell.fit(Xh, yh)

    joblib.dump(
        halvlek_modell,
        HALVLEK_MODELL
    )

    print("Halvleksmodellen sparad.")

    print("\nBåda modellerna är klara!")


# ============================================================
# OCR – LÄS NY MATCH
# ============================================================

def las_ny_match():

    if not SIFFER_MODELL.exists():
        print("Siffermodellen saknas. Träna först.")
        return

    if not HALVLEK_MODELL.exists():
        print("Halvleksmodellen saknas. Träna först.")
        return

    with open(
        INSTALLNINGAR,
        "r",
        encoding="utf-8"
    ) as f:
        inst = json.load(f)

    rois = inst["rois"]

    cap, info = oppna_video()

    if cap is None:
        return

    if (
        info["bredd"] != inst["bredd"]
        or info["hojd"] != inst["hojd"]
    ):
        print(
            "VARNING: Videons upplösning skiljer sig "
            "från träningsvideon."
        )
        print(
            "Den här versionen kräver samma upplösning "
            "och grafikplacering."
        )
        cap.release()
        return

    modell = joblib.load(
        SIFFER_MODELL
    )

    halvlek_modell = joblib.load(
        HALVLEK_MODELL
    )

    resultat = []

    antal = int(
        info["langd"] // INTERVALL
    ) + 1

    print("\nLäser matchen...")

    for i in range(antal):

        sekund = i * INTERVALL

        frame = hamta_frame(
            cap,
            sekund,
            info["fps"]
        )

        if frame is None:
            continue

        siffror = []

        for position in range(4):

            crop = klipp(
                frame,
                rois[str(position)]
            )

            bild = forbered_siffra(crop)

            hog = skapa_hog(bild)

            prediktion = modell.predict(
                [hog]
            )[0]

            siffror.append(str(prediktion))

        tid = "".join(siffror)

        minuter = int(tid[:2])
        sekunder = int(tid[2:])

        giltig = sekunder < 60 and minuter * 60 + sekunder <= MAX_TID

        if giltig:
            tid = f"{tid[:2]}:{tid[2:]}"
        else:
            tid = None

        halvlek_crop = klipp(
            frame,
            rois["4"]
        )

        halvlek_bild = forbered_siffra(
            halvlek_crop
        )

        halvlek_hog = skapa_hog(
            halvlek_bild
        )

        halvlek = halvlek_modell.predict(
            [halvlek_hog]
        )[0]

        resultat.append({
            "Filmsekund": sekund,
            "Filmtid": (
                f"{sekund // 60:02d}:"
                f"{sekund % 60:02d}"
            ),
            "Matchklocka": tid,
            "Halvlek": int(halvlek)
        })

        if i % 10 == 0:
            print(
                f"Läser {sekund} av "
                f"{int(info['langd'])} sekunder"
            )

    cap.release()

    df = pd.DataFrame(resultat)

    utfil = MAPP / "matchresultat.csv"

    df.to_csv(
        utfil,
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    print("\nKLART!")
    print(f"Resultat sparat i: {utfil}")



# ============================================================
# MATCHPROTOKOLL OCH SPELARHIGHLIGHTS
# ============================================================

HANDELSFIL = MAPP / "valda_spelarhandelser.csv"


# Senast avlästa matchuppgifter. Sparas även i matchinformation.json.
AKTUELL_MATCHINFO = {}
MATCHINFO_FIL = MAPP / "matchinformation.json"


def las_matchprotokoll_pdf(pdf_fil, halvlekslangd_minuter=None):
    """Läser matchhuvud och tabellrader ur Svenska Handbollförbundets arbetsprotokoll.

    Kolumnerna identifieras med sina X-positioner i PDF:en. Därmed fungerar
    även lag som förkortas visuellt i tabellen (t.ex. 'IK Sävehof G...').
    Returnerar spelarlista och samtliga händelser. Matchhuvudet sparas i
    AKTUELL_MATCHINFO och MAPP/matchinformation.json.
    """
    try:
        import fitz
    except ImportError:
        raise RuntimeError(
            "PDF-läsning kräver PyMuPDF. Installera med: "
            "python -m pip install pymupdf"
        )

    global AKTUELL_MATCHINFO
    if halvlekslangd_minuter is None:
        halvlekslangd_minuter = hamta_aktiv_halvlekslangd()

    doc = fitz.open(pdf_fil)
    if len(doc) == 0:
        raise ValueError("PDF-filen är tom.")

    # Läs matchuppgifterna från första sidans huvud.
    huvudtext = doc[0].get_text("text")
    matchinfo = {
        "Matchnummer": "",
        "Serie": "",
        "Datum": "",
        "Matchstart": "",
        "Arena": "",
        "Hemmalag": "",
        "Bortalag": "",
        "Halvlekslangd_minuter": int(halvlekslangd_minuter),
    }

    m = re.search(r"Match\s*nr\s*:\s*(.*?)\s+Serie\s*:\s*(.+)", huvudtext, re.I)
    if m:
        matchinfo["Matchnummer"] = m.group(1).strip()
        matchinfo["Serie"] = m.group(2).splitlines()[0].strip()

    m = re.search(r"Datum\s*:\s*(\d{4}-\d{2}-\d{2})\s+Kl\s*:\s*(\d{1,2}:\d{2})", huvudtext, re.I)
    if m:
        matchinfo["Datum"] = m.group(1)
        matchinfo["Matchstart"] = m.group(2)

    m = re.search(r"Arena\s*:\s*(.+)", huvudtext, re.I)
    if m:
        matchinfo["Arena"] = m.group(1).splitlines()[0].strip()

    # Lagnamnen står på egen rad ovanför tabellrubrikerna.
    for rad in huvudtext.splitlines():
        rad = rad.strip()
        if " - " in rad and not re.search(r"\d{1,2}:\d{2}", rad):
            delar = re.split(r"\s+-\s+", rad, maxsplit=1)
            if len(delar) == 2:
                matchinfo["Hemmalag"] = delar[0].strip()
                matchinfo["Bortalag"] = delar[1].strip()
                break

    laglista = [matchinfo["Hemmalag"], matchinfo["Bortalag"]]
    spelare = {}
    handelser = []
    halvlek = 1

    def text_i_kolumn(ordlista, x_min, x_max):
        val = [w for w in ordlista if x_min <= w[0] < x_max]
        return " ".join(w[4] for w in sorted(val, key=lambda w: w[0])).strip()

    def normalisera_lag(lagtext):
        if not lagtext:
            return ""
        kompakt = re.sub(r"\s+", " ", lagtext).strip()
        for fullt in laglista:
            if fullt and (kompakt.casefold() == fullt.casefold() or
                          fullt.casefold().startswith(kompakt.replace("...", "").casefold().rstrip())):
                return fullt
        # Förkortningen 'IK Sävehof G...' matchas mot hemmalaget.
        utan_ellips = kompakt.replace("...", "").strip()
        kandidater = [lag for lag in laglista if lag and lag.casefold().startswith(utan_ellips.casefold())]
        return kandidater[0] if len(kandidater) == 1 else kompakt

    for sida in doc:
        ordlista = sida.get_text("words")
        # Samla ord på samma tabellrad. PDF:ens tabell har fasta kolumnstarter.
        grupper = {}
        for w in ordlista:
            y = round(w[1], 1)
            grupper.setdefault(y, []).append(w)

        for y in sorted(grupper):
            ws = sorted(grupper[y], key=lambda w: w[0])
            radnr_text = text_i_kolumn(ws, 40, 73)
            if not re.fullmatch(r"\d{1,3}", radnr_text):
                continue

            tid_text = text_i_kolumn(ws, 73, 108)
            if not re.fullmatch(r"\d{1,2}:\d{2}", tid_text):
                continue

            mm, ss = map(int, tid_text.split(":"))
            if ss >= 60:
                continue
            protokollsek = mm * 60 + ss
            mal = text_i_kolumn(ws, 108, 140)
            lag = normalisera_lag(text_i_kolumn(ws, 140, 216))
            handelse = text_i_kolumn(ws, 216, 376)
            nummer_text = text_i_kolumn(ws, 376, 401)
            namn = text_i_kolumn(ws, 401, 760)

            if "2:a halvlek startades" in handelse.casefold():
                halvlek = 2
            halvlekstid = protokollsek if halvlek == 1 else protokollsek - int(halvlekslangd_minuter) * 60
            if halvlekstid < 0:
                halvlekstid = 0

            nummer = int(nummer_text) if re.fullmatch(r"\d{1,2}", nummer_text) else None
            if nummer is not None and namn:
                nyckel = (lag.casefold(), nummer, namn.casefold())
                spelare[nyckel] = {"Lag": lag, "Nummer": nummer, "Spelare": namn}

            # Behåll även händelser utan spelare, t.ex. timeout och tilldömd 7-m.
            if handelse:
                handelser.append({
                    "Rad": int(radnr_text),
                    "Halvlek": halvlek,
                    "Protokolltid": tid_text,
                    "Matchklocka": f"{halvlekstid // 60:02d}:{halvlekstid % 60:02d}",
                    "Stallning": mal,
                    "Lag": lag,
                    "Händelse": handelse,
                    "Nummer": nummer if nummer is not None else "",
                    "Spelare": namn,
                })

    doc.close()

    AKTUELL_MATCHINFO = matchinfo
    MAPP.mkdir(parents=True, exist_ok=True)
    with open(MATCHINFO_FIL, "w", encoding="utf-8") as f:
        json.dump(matchinfo, f, ensure_ascii=False, indent=4)

    unika_spelare = sorted(
        spelare.values(),
        key=lambda x: (x["Lag"].casefold(), x["Nummer"], x["Spelare"].casefold())
    )
    # Radnummer gör att två likadana händelser på samma matchtid inte slås ihop.
    unika_handelser = []
    sedda_rader = set()
    for post in handelser:
        if post["Rad"] not in sedda_rader:
            sedda_rader.add(post["Rad"])
            unika_handelser.append(post)

    print("\n--- Matchuppgifter lästa från PDF ---")
    for nyckel in ["Matchnummer", "Serie", "Datum", "Matchstart", "Arena", "Hemmalag", "Bortalag"]:
        print(f"{nyckel}: {matchinfo[nyckel] or '(saknas)'}")
    print(f"Halvlekslängd (manuellt inställd): {halvlekslangd_minuter} minuter")
    print(f"Läste {len(unika_handelser)} protokollrader och {len(unika_spelare)} spelare.")
    print(f"Matchinformationen sparades i: {MATCHINFO_FIL}")

    return unika_spelare, unika_handelser


def valj_spelare(spelarlista):
    print("\n--- Välj spelare ---")
    print("Spelare som hittats i matchprotokollet:\n")
    for i, spelare in enumerate(spelarlista, start=1):
        print(
            f"{i}. {spelare['Spelare']}  "
            f"(nr {spelare['Nummer']}, {spelare['Lag']})"
        )

    while True:
        val = input("\nAnge spelarens nummer i listan (0 = avbryt): ").strip()
        if val == "0":
            return None
        if val.isdigit() and 1 <= int(val) <= len(spelarlista):
            return spelarlista[int(val) - 1]
        print("Ogiltigt val. Välj ett nummer i listan eller 0.")


def tid_till_sekunder(varde):
    if pd.isna(varde):
        return None
    match = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", str(varde))
    if not match:
        return None
    minuter, sekunder = map(int, match.groups())
    if sekunder >= 60 or minuter * 60 + sekunder > MAX_TID:
        return None
    return minuter * 60 + sekunder



def las_matchresultat_csv(csv_fil):
    df = pd.read_csv(
        csv_fil,
        sep=None,
        engine="python",
        encoding="utf-8-sig"
    )

    df.columns = [
        str(c).replace("\ufeff", "").strip()
        for c in df.columns
    ]

    krav = ["Filmsekund", "Matchklocka", "Halvlek"]
    saknas = [kol for kol in krav if kol not in df.columns]

    if saknas:
        raise ValueError(
            "CSV-filen saknar kolumn(er): " + ", ".join(saknas)
        )

    df["Filmsekund"] = pd.to_numeric(
        df["Filmsekund"], errors="coerce"
    )

    df["Matchsekunder"] = df["Matchklocka"].map(
        tid_till_sekunder
    )

    df["Halvlek"] = pd.to_numeric(
        df["Halvlek"], errors="coerce"
    )

    df = df.dropna(
        subset=["Filmsekund", "Matchsekunder", "Halvlek"]
    ).copy()

    df["Filmsekund"] = df["Filmsekund"].astype(float)
    df["Matchsekunder"] = df["Matchsekunder"].astype(int)
    df["Halvlek"] = df["Halvlek"].astype(int)

    # Endast giltiga halvlekar får användas.
    df = df[df["Halvlek"].isin([1, 2])].copy()

    df = df.sort_values("Filmsekund").reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "CSV-filen innehåller inga giltiga matchklockor."
        )

    return df



def hitta_halvleksskarv(df, halvlekslangd_minuter=None):
    """
    Hittar övergången mellan halvlek 1 och 2.
    Använder OCR-kolumnen Halvlek i första hand.
    Matchklockans återställning används som reservmetod.
    """

    # Försök hitta övergången via halvlekskolumnen
    if "Halvlek" in df.columns:
        halvlek = pd.to_numeric(df["Halvlek"], errors="coerce")

        # Hitta första raden där halvlek 2 har registrerats
        for i in range(1, len(df)):
            if halvlek.iloc[i] == 2 and (halvlek.iloc[:i] == 1).any():
                return df.index[i]

    # Reservmetod: använd matchklockans återställning
    if halvlekslangd_minuter is None:
        halvlekslangd_minuter = hamta_aktiv_halvlekslangd()

    grans = max(60, (halvlekslangd_minuter - 2) * 60)
    sett_nara_slut = False

    for i, rad in df.iterrows():
        t = int(rad["Matchsekunder"])

        if t >= grans:
            sett_nara_slut = True
        elif sett_nara_slut and t <= 5 * 60:
            return i

    raise ValueError(
        "Kunde inte hitta övergången mellan halvlekarna i CSV-filen. "
        "Kontrollera att matchklockan eller halvlekssiffran har lästs korrekt."
    )




def koppla_handelser_till_video(handelser, df):
    resultat = []

    for post in handelser:
        # Välj endast videorader från rätt halvlek.
        delmangd = df[
            df["Halvlek"] == int(post["Halvlek"])
        ]

        kopia = dict(post)

        matchsek = tid_till_sekunder(post["Matchklocka"])

        if delmangd.empty or matchsek is None:
            filmsek, diff = None, None
        else:
            skillnad = (
                delmangd["Matchsekunder"] - matchsek
            ).abs()

            idx = skillnad.idxmin()

            filmsek = float(df.loc[idx, "Filmsekund"])
            diff = int(skillnad.loc[idx])

        kopia["Filmsekund"] = filmsek
        kopia["AvvikelseSekunder"] = diff
        kopia["Kontrollera"] = (
            "JA" if diff is None or diff > 15 else "NEJ"
        )

        resultat.append(kopia)

    return pd.DataFrame(resultat)



def hitta_spelarhandelser():
    print("\n--- Välj spelare och hitta spelarens händelser ---")

    pdf_fil = valj_fil("Välj matchprotokollets PDF:", {".pdf"})
    if not pdf_fil:
        print("Ingen PDF-fil vald.")
        return

    csv_standard = str(MAPP / "matchresultat.csv")
    csv_fil = valj_fil(
        "Välj matchresultatets CSV-fil:", {".csv"}, standard=csv_standard
    )
    if not csv_fil:
        print("Ingen CSV-fil vald.")
        return

    spelarlista, alla_handelser = las_matchprotokoll_pdf(
        pdf_fil, hamta_aktiv_halvlekslangd()
    )

    if not spelarlista:
        print("Hittade inga spelare i matchprotokollet.")
        return

    vald = valj_spelare(spelarlista)
    if vald is None:
        print("Spelarvalet avbröts.")
        return

    # Hämta spelarens händelser, men filtrera bort alla aktiveringar
    valda = [
        h for h in alla_handelser
        if h["Lag"].casefold() == vald["Lag"].casefold()
        and h["Nummer"] == vald["Nummer"]
        and h["Spelare"].casefold() == vald["Spelare"].casefold()
        and "aktiver" not in str(h.get("Händelse", "")).casefold()
    ]

    if not valda:
        print(
            "Hittade inga highlight-händelser för den valda spelaren "
            "(aktiveringar har filtrerats bort)."
        )
        return

    df = las_matchresultat_csv(csv_fil)
    kopplade = koppla_handelser_till_video(valda, df)

    MAPP.mkdir(parents=True, exist_ok=True)
    kopplade.to_csv(HANDELSFIL, index=False, sep=";", encoding="utf-8-sig")

    print(
        f"\nHändelser för {vald['Spelare']} "
        f"(nr {vald['Nummer']}, {vald['Lag']}):"
    )

    for _, rad in kopplade.iterrows():
        film = (
            "kunde inte hittas" if pd.isna(rad["Filmsekund"])
            else f"filmsekund {rad['Filmsekund']:.1f}"
        )

        kontroll = (
            " – KONTROLLERA TIDEN"
            if rad["Kontrollera"] == "JA" else ""
        )

        print(
            f"Halvlek {int(rad['Halvlek'])}, {rad['Protokolltid']} – "
            f"{rad['Händelse']} -> {film}{kontroll}"
        )

    print(f"\nHändelserna sparade i: {HANDELSFIL}")
    print(
        "\nAktiveringar har filtrerats bort. "
        "Endast övriga spelarhändelser har tagits med. "
        "Händelser med mer än 15 sekunders tidsskillnad "
        "markeras för kontroll."
    )


def skapa_titelbild(bildfil, matchinfo, handelse_df, bredd, hojd):
    """Skapar en grafisk titelbild med matchuppgifter och klippta händelser."""
    from PIL import Image, ImageDraw, ImageFont

    # Mörk TV-inspirerad bakgrund med diskreta färgfält.
    img = Image.new("RGB", (bredd, hojd), (12, 22, 38))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, bredd, max(8, int(hojd * 0.018))), fill=(232, 75, 55))
    draw.rectangle((0, int(hojd * 0.70), bredd, hojd), fill=(18, 36, 58))

    font_candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    bold_candidates = [
        r"C:\Windows\Fonts\arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    def font(size, bold=False):
        for path in (bold_candidates if bold else font_candidates):
            try:
                return ImageFont.truetype(path, size=max(10, size))
            except OSError:
                pass
        return ImageFont.load_default()

    scale = min(bredd / 1280, hojd / 720)
    title_font = font(int(39 * scale), True)
    team_font = font(int(29 * scale), True)
    meta_font = font(int(17 * scale))
    section_font = font(int(21 * scale), True)
    event_font = font(int(16 * scale))
    small_font = font(int(13 * scale))
    margin = int(58 * scale)
    y = int(38 * scale)

    draw.text((margin, y), "MATCHHIGHLIGHTS", font=title_font, fill=(255, 255, 255))
    y += int(65 * scale)
    home = matchinfo.get("Hemmalag") or "Hemmalag"
    away = matchinfo.get("Bortalag") or "Bortalag"
    teams = f"{home}   –   {away}"
    draw.text((margin, y), teams, font=team_font, fill=(255, 205, 85))
    y += int(48 * scale)

    metadata = [
        ("Serie", matchinfo.get("Serie")),
        ("Matchnr", matchinfo.get("Matchnummer")),
        ("Datum", matchinfo.get("Datum")),
        ("Avkast", matchinfo.get("Matchstart")),
        ("Arena", matchinfo.get("Arena")),
    ]
    meta_line = "   |   ".join(f"{k}: {v}" for k, v in metadata if v)
    # Dela upp metadata i två rader om den inte ryms.
    max_width = bredd - 2 * margin
    words = meta_line.split("   |   ")
    lines, current = [], ""
    for item in words:
        candidate = item if not current else current + "   |   " + item
        if draw.textbbox((0, 0), candidate, font=meta_font)[2] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = item
    if current:
        lines.append(current)
    for line in lines[:2]:
        draw.text((margin, y), line, font=meta_font, fill=(205, 218, 232))
        y += int(27 * scale)

    y += int(12 * scale)
    draw.line((margin, y, bredd - margin, y), fill=(75, 98, 125), width=max(1, int(2 * scale)))
    y += int(17 * scale)
    draw.text((margin, y), "HÄNDELSER I DEN HÄR FILMEN", font=section_font, fill=(255, 255, 255))
    y += int(38 * scale)

    # Lista varje händelse som faktiskt klippts in, i samma tidsordning som klippen.
    events = []
    for _, row in handelse_df.iterrows():
        half = row.get("Halvlek", "")
        clock = row.get("Protokolltid", "")
        event = str(row.get("Händelse", "Händelse"))
        number = row.get("Nummer", "")
        player = str(row.get("Spelare", "") or "").strip()
        team = str(row.get("Lag", "") or "").strip()
        try:
            number_txt = str(int(float(number)))
        except (TypeError, ValueError):
            number_txt = str(number).strip()
        who = (f"#{number_txt} {player}" if player and number_txt else player)
        detail = " – ".join(x for x in [who, team] if x)
        label = f"H{half}  {clock}   {event}"
        if detail:
            label += f"   ({detail})"
        events.append(label)

    # Anpassa antalet spalter så att samtliga klippta händelser får plats.
    available_h = max(1, hojd - y - int(25 * scale))
    columns = min(3, max(1, (len(events) + 11) // 12))
    per_col = max(1, (len(events) + columns - 1) // columns)
    row_h = max(1, available_h // per_col)
    col_gap = int(22 * scale)
    col_w = (bredd - 2 * margin - col_gap * (columns - 1)) // columns
    # Minska textstorleken om det finns ovanligt många händelser.
    event_font = font(max(9, min(int(16 * scale), int(row_h * 0.72))))
    for idx, label in enumerate(events):
        col = idx // per_col
        row = idx % per_col
        x = margin + col * (col_w + col_gap)
        yy = y + row * row_h
        # Korta endast mycket långa textrader visuellt; händelsen finns kvar i listan.
        while label and draw.textbbox((0, 0), label, font=event_font)[2] > col_w:
            label = label[:-2].rstrip() + "…"
        draw.text((x, yy), label, font=event_font, fill=(224, 233, 242))
    img.save(bildfil, quality=95)



def skapa_spelar_highlights():
    print("\n--- Skapa highlight-video ---")
    if not HANDELSFIL.exists():
        print("Kör först menyval 6 och välj spelare från matchprotokollet.")
        return

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print(
            "FFmpeg hittades inte. Installera FFmpeg och se till att "
            "programmet finns i Windows PATH."
        )
        return

    handelse_df = pd.read_csv(HANDELSFIL, sep=";", encoding="utf-8-sig")
    handelse_df = handelse_df.dropna(subset=["Filmsekund"])
    if handelse_df.empty:
        print("Det finns inga händelser med giltig filmtid att klippa ut.")
        return

    spelarnamn = str(handelse_df.iloc[0]["Spelare"])
    spelarnummer = int(handelse_df.iloc[0]["Nummer"])
    video_fil = valj_fil(
        "Välj originalvideon:", {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".wmv"}
    )
    if not video_fil:
        print("Ingen videofil vald.")
        return

    try:
        fore_text = input("Sekunder före händelsen [10]: ").strip()
        efter_text = input("Sekunder efter händelsen [5]: ").strip()
        fore = 10 if not fore_text else max(0, int(fore_text))
        efter = 5 if not efter_text else max(0, int(efter_text))
    except ValueError:
        print("Ange antal sekunder som heltal.")
        return

    filnamn_person = re.sub(r"[^A-Za-z0-9_-]+", "_", spelarnamn).strip("_")
    highlightfil = MAPP / f"Highlights_nr{spelarnummer}_{filnamn_person}.mp4"
    temp_mapp = MAPP / "temp_spelar_klipp"
    temp_mapp.mkdir(parents=True, exist_ok=True)
    klipplista = []
    handelse_df = handelse_df.sort_values("Filmsekund").reset_index(drop=True)

    # Läs originalvideons bildfrekvens innan klippen skapas. Alla delar av
    # slutfilmen måste ha samma bildfrekvens för att undvika felaktig hastighet.
    import cv2
    cap = cv2.VideoCapture(str(video_fil))
    bredd = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    hojd = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not fps or fps < 1 or fps > 120:
        fps = 25.0
    fps_text = f"{fps:.3f}"

    try:
        for i, rad in handelse_df.iterrows():
            filmsek = float(rad["Filmsekund"])
            start = max(0, filmsek - fore)
            slut = filmsek + efter
            langd = slut - start
            klippfil = temp_mapp / f"handelse_{i+1:02d}.mp4"

            kommando = [
                ffmpeg, "-y", "-ss", f"{start:.3f}", "-i", video_fil,
                "-t", f"{langd:.3f}", "-map", "0:v:0", "-map", "0:a?",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-r", fps_text, "-vsync", "1",
                "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
                str(klippfil)
            ]
            print(
                f"Klipper händelse {i+1}/{len(handelse_df)}: "
                f"{rad['Händelse']} vid filmsekund {filmsek:.1f}..."
            )
            korning = subprocess.run(kommando, capture_output=True, text=True)
            if korning.returncode != 0 or not klippfil.exists():
                raise RuntimeError(
                    f"FFmpeg kunde inte skapa klipp {i+1}:\n" + korning.stderr[-2000:]
                )
            klipplista.append(klippfil)

        # Skapa en fem sekunder lång titelvideo i samma format som originalet.
        matchinfo = {}
        if MATCHINFO_FIL.exists():
            try:
                matchinfo = json.loads(MATCHINFO_FIL.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                print("Varning: matchinformation.json kunde inte läsas.")

        titelbild = temp_mapp / "titelbild.png"
        titelfil = temp_mapp / "titel_5_sekunder.mp4"
        skapa_titelbild(titelbild, matchinfo, handelse_df, bredd, hojd)
        kommando = [
            ffmpeg, "-y", "-loop", "1", "-framerate", fps_text,
            "-i", str(titelbild), "-f", "lavfi", "-i",
            "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-t", "5", "-r", fps_text, "-vsync", "1", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
            "-shortest", str(titelfil)
        ]
        korning = subprocess.run(kommando, capture_output=True, text=True)
        if korning.returncode != 0 or not titelfil.exists():
            raise RuntimeError("Kunde inte skapa titelbildsvideon:\n" + korning.stderr[-2000:])

        # Titelbilden placeras först, följd av samtliga händelseklipp.
        alla_klipp = [titelfil] + klipplista
        lista_fil = temp_mapp / "klipplista.txt"
        with open(lista_fil, "w", encoding="utf-8") as f:
            for fil in alla_klipp:
                sokvag = str(fil.resolve()).replace("\\", "/")
                sokvag = sokvag.replace("'", r"'\''")
                f.write(f"file '{sokvag}'\n")

        kommando = [
            ffmpeg, "-y", "-f", "concat", "-safe", "0",
            "-i", str(lista_fil),
            # Slutlig omkodning ger jämna tidsstämplar och normal hastighet
            # även om originalvideon har variabel bildfrekvens.
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-r", fps_text, "-vsync", "1",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            str(highlightfil)
        ]
        korning = subprocess.run(kommando, capture_output=True, text=True)
        if korning.returncode != 0 or not highlightfil.exists():
            raise RuntimeError(
                "Kunde inte slå ihop händelseklippen:\n" + korning.stderr[-2000:]
            )

        print("\nKLART! Highlight-videon är skapad:")
        print(highlightfil.resolve())

    except Exception as e:
        print("\nEtt fel uppstod när videon skapades:")
        print(e)
    finally:
        if highlightfil.exists():
            for fil in temp_mapp.glob("*"):
                try:
                    fil.unlink()
                except OSError:
                    pass
            try:
                temp_mapp.rmdir()
            except OSError:
                pass


# ============================================================
# MATCHPROFILER
# ============================================================

PROFILER_MAPP = MAPP / "profiler"
AKTIV_PROFIL_FIL = MAPP / "aktiv_profil.json"


def _profil_slug(namn):
    import unicodedata
    text = unicodedata.normalize("NFKD", namn).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    return text or "Matchprofil"


def _las_profilinfo(profilmapp):
    fil = profilmapp / "profil.json"
    if not fil.exists():
        raise RuntimeError(f"Matchprofilen saknar profilfil: {fil}")
    info = json.loads(fil.read_text(encoding="utf-8"))
    if "halvlekslangd_minuter" not in info:
        raise RuntimeError(
            f"Matchprofilen '{info.get('namn', profilmapp.name)}' saknar inställd halvlekslängd. "
            "Öppna Hantera matchprofiler och ange rätt längd."
        )
    langd = int(info["halvlekslangd_minuter"])
    if not 1 <= langd <= 30:
        raise RuntimeError(f"Ogiltig halvlekslängd i profilen: {langd} minuter.")
    info["halvlekslangd_minuter"] = langd
    return info


def hamta_aktiv_halvlekslangd():
    """Returnerar halvlekslängden från aktiv profil, aldrig från en reservkonstant."""
    if HALVLEKSLANGD_MINUTER is None:
        raise RuntimeError("Ingen matchprofil är aktiverad. Starta programmet via huvudmenyn.")
    return int(HALVLEKSLANGD_MINUTER)


def aktivera_profil(profilmapp):
    global DATA_MAPP, SIFFER_MAPP, HALVLEK_MAPP, MODELL_MAPP
    global INSTALLNINGAR, SIFFER_MODELL, HALVLEK_MODELL
    global HALVLEKSLANGD_MINUTER, PROFIL_VISNINGSNAMN, PROFIL_NAMN
    info = _las_profilinfo(profilmapp)
    PROFIL_NAMN = profilmapp.name
    PROFIL_VISNINGSNAMN = info.get("namn", profilmapp.name)
    HALVLEKSLANGD_MINUTER = int(info["halvlekslangd_minuter"])
    DATA_MAPP = profilmapp / "traningsdata"
    SIFFER_MAPP = DATA_MAPP / "siffror"
    HALVLEK_MAPP = DATA_MAPP / "halvlek"
    MODELL_MAPP = profilmapp / "modell"
    INSTALLNINGAR = MODELL_MAPP / "installningar.json"
    SIFFER_MODELL = MODELL_MAPP / "siffermodell.joblib"
    HALVLEK_MODELL = MODELL_MAPP / "halvlekmodell.joblib"
    skapa_mappar()
    AKTIV_PROFIL_FIL.write_text(json.dumps({"profil": PROFIL_NAMN}, ensure_ascii=False, indent=2), encoding="utf-8")


def initiera_profiler():
    PROFILER_MAPP.mkdir(parents=True, exist_ok=True)
    standard = PROFILER_MAPP / "Standardprofil"
    if not standard.exists():
        standard.mkdir(parents=True)
        # Migrera befintlig träning och modell till standardprofilen utan att ta bort originalen.
        import shutil as _shutil
        for namn in ("traningsdata", "modell"):
            kall = MAPP / namn
            mal = standard / namn
            if kall.exists() and not mal.exists():
                _shutil.copytree(kall, mal)
    (standard / "profil.json").write_text(json.dumps({"namn":"Standardprofil", "halvlekslangd_minuter":20}, ensure_ascii=False, indent=2), encoding="utf-8") if not (standard / "profil.json").exists() else None
    aktiv = "Standardprofil"
    if AKTIV_PROFIL_FIL.exists():
        try:
            aktiv = json.loads(AKTIV_PROFIL_FIL.read_text(encoding="utf-8")).get("profil", "Standardprofil")
        except Exception:
            pass
    val = PROFILER_MAPP / aktiv
    if not val.exists():
        val = standard
    aktivera_profil(val)


def lista_profiler():
    return sorted([x for x in PROFILER_MAPP.iterdir() if x.is_dir()], key=lambda x:x.name.casefold())


def valj_matchprofil():
    profiler = lista_profiler()
    print("\n--- Välj matchprofil ---")
    for i, prof in enumerate(profiler, 1):
        info = _las_profilinfo(prof)
        mark = " [AKTIV]" if prof.name == PROFIL_NAMN else ""
        print(f"{i}. {info.get('namn', prof.name)} – {info['halvlekslangd_minuter']} min{mark}")
    print("0. Avbryt")
    val = input("Välj profilnummer: ").strip()
    if val.isdigit() and 1 <= int(val) <= len(profiler):
        aktivera_profil(profiler[int(val)-1])
        print(f"Aktiv profil: {PROFIL_VISNINGSNAMN}")


def hantera_matchprofiler():
    while True:
        print("\n--- Hantera matchprofiler ---")
        print("1. Skapa ny matchprofil")
        print("2. Välj/byta aktiv matchprofil")
        print("3. Ändra halvlekslängd för aktiv profil")
        print("0. Tillbaka")
        val = input("Välj alternativ: ").strip()
        if val == "0":
            return
        elif val == "1":
            namn = input("Namn på den nya profilen: ").strip()
            if not namn:
                print("Namnet får inte vara tomt.")
                continue
            slug = _profil_slug(namn)
            mal = PROFILER_MAPP / slug
            if mal.exists():
                print("En profil med det namnet finns redan.")
                continue
            try:
                langd = int(input("Halvlekslängd i hela minuter (1–30): ").strip())
                if not 1 <= langd <= 30:
                    raise ValueError
            except ValueError:
                print("Ange ett heltal mellan 1 och 30.")
                continue
            mal.mkdir(parents=True)
            (mal / "profil.json").write_text(json.dumps({"namn":namn, "halvlekslangd_minuter":langd}, ensure_ascii=False, indent=2), encoding="utf-8")
            aktivera_profil(mal)
            print("Ny profil skapad och aktiverad. Samla träningsbilder och träna modeller för den nya grafikplaceringen.")
        elif val == "2":
            valj_matchprofil()
        elif val == "3":
            try:
                langd = int(input("Ny halvlekslängd (1–30 minuter): ").strip())
                if not 1 <= langd <= 30:
                    raise ValueError
                info = _las_profilinfo(PROFILER_MAPP / PROFIL_NAMN)
                info["halvlekslangd_minuter"] = langd
                (PROFILER_MAPP / PROFIL_NAMN / "profil.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
                HALVLEKSLANGD_MINUTER = langd
                print(f"Halvlekslängden är nu {langd} minuter.")
            except ValueError:
                print("Ange ett heltal mellan 1 och 30.")
        else:
            print("Ogiltigt val.")




def hitta_spelarhandelser():
    print("\n--- Välj spelare och hitta spelarens händelser ---")

    pdf_fil = valj_fil("Välj matchprotokollets PDF:", {".pdf"})
    if not pdf_fil:
        print("Ingen PDF-fil vald.")
        return

    csv_standard = str(MAPP / "matchresultat.csv")
    csv_fil = valj_fil(
        "Välj matchresultatets CSV-fil:", {".csv"}, standard=csv_standard
    )
    if not csv_fil:
        print("Ingen CSV-fil vald.")
        return

    spelarlista, alla_handelser = las_matchprotokoll_pdf(
        pdf_fil, hamta_aktiv_halvlekslangd()
    )

    if not spelarlista:
        print("Hittade inga spelare i matchprotokollet.")
        return

    vald = valj_spelare(spelarlista)
    if vald is None:
        print("Spelarvalet avbröts.")
        return

    # Hämta spelarens händelser, men filtrera bort alla aktiveringar
    valda = [
        h for h in alla_handelser
        if h["Lag"].casefold() == vald["Lag"].casefold()
        and h["Nummer"] == vald["Nummer"]
        and h["Spelare"].casefold() == vald["Spelare"].casefold()
        and "aktiver" not in str(h.get("Händelse", "")).casefold()
    ]

    if not valda:
        print(
            "Hittade inga highlight-händelser för den valda spelaren "
            "(aktiveringar har filtrerats bort)."
        )
        return

    df = las_matchresultat_csv(csv_fil)
    kopplade = koppla_handelser_till_video(valda, df)

    MAPP.mkdir(parents=True, exist_ok=True)
    kopplade.to_csv(HANDELSFIL, index=False, sep=";", encoding="utf-8-sig")

    print(
        f"\nHändelser för {vald['Spelare']} "
        f"(nr {vald['Nummer']}, {vald['Lag']}):"
    )

    for _, rad in kopplade.iterrows():
        film = (
            "kunde inte hittas" if pd.isna(rad["Filmsekund"])
            else f"filmsekund {rad['Filmsekund']:.1f}"
        )

        kontroll = (
            " – KONTROLLERA TIDEN"
            if rad["Kontrollera"] == "JA" else ""
        )

        print(
            f"Halvlek {int(rad['Halvlek'])}, {rad['Protokolltid']} – "
            f"{rad['Händelse']} -> {film}{kontroll}"
        )

    print(f"\nHändelserna sparade i: {HANDELSFIL}")
    print(
        "\nAktiveringar har filtrerats bort. "
        "Endast övriga spelarhändelser har tagits med. "
        "Händelser med mer än 15 sekunders tidsskillnad "
        "markeras för kontroll."
    )



def justera_handelsetider():
    """Låt användaren finjustera händelser mot stillbilder från originalvideon."""
    if not HANDELSFIL.exists():
        print("Kör först menyvalet 'Välj spelare och hitta spelarens händelser'.")
        return

    handelser = pd.read_csv(HANDELSFIL, sep=";", encoding="utf-8-sig")
    if handelser.empty or "Filmsekund" not in handelser.columns:
        print("Händelsefilen innehåller inga händelser att justera.")
        return

    handelser["Filmsekund"] = pd.to_numeric(handelser["Filmsekund"], errors="coerce")
    giltiga = handelser["Filmsekund"].notna()
    if not giltiga.any():
        print("Ingen händelse har en giltig videotid.")
        return

    video_fil = valj_fil(
        "Välj originalvideon för tidsjusteringen:",
        {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".wmv"}
    )
    if not video_fil:
        print("Ingen videofil vald.")
        return

    import tkinter as tk
    from tkinter import messagebox
    from PIL import Image, ImageTk

    cap = cv2.VideoCapture(str(video_fil))
    if not cap.isOpened():
        print("Kunde inte öppna videofilen.")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0
    duration = total_frames / fps if total_frames > 0 else float("inf")

    root = tk.Tk()
    root.title("Justera händelsetider – Handboll OCR")
    root.geometry("1050x780")
    root.minsize(900, 700)

    header = tk.Label(root, text="Manuell tidsjustering", font=("Arial", 18, "bold"))
    header.pack(pady=(12, 4))
    info = tk.Label(root, text="", font=("Arial", 11), justify="center")
    info.pack(pady=4)
    image_label = tk.Label(root, text="Läser videobild…", bg="#202020", fg="white")
    image_label.pack(fill="both", expand=False, padx=12, pady=5)

    time_label = tk.Label(root, text="", font=("Arial", 17, "bold"))
    time_label.pack(pady=4)
    # Tidsknapparna placeras direkt under videotiden så att de inte
    # hamnar utanför fönstret på skärmar med lägre upplösning.
    button_frame = tk.Frame(root)
    button_frame.pack(pady=5)

    listbox = tk.Listbox(root, height=5, font=("Arial", 10), exportselection=False)
    listbox.pack(fill="x", padx=12, pady=4)

    nav_frame = tk.Frame(root)
    nav_frame.pack(pady=4)
    status = tk.Label(root, text="Ändringar sparas när du klickar på Spara och stäng.", fg="#555555")
    status.pack(pady=(4, 10))

    valid_indices = [i for i in handelser.index if pd.notna(handelser.at[i, "Filmsekund"])]
    selected = {"index": valid_indices[0]}
    photo_ref = {"image": None}
    changed = {"value": False}
    saved = {"value": False}

    def event_text(i):
        r = handelser.loc[i]
        half = r.get("Halvlek", "?")
        clock = r.get("Protokolltid", r.get("Matchklocka", ""))
        event = r.get("Händelse", "Händelse")
        player = r.get("Spelare", "")
        team = r.get("Lag", "")
        return f"H{i+1}: H{half} {clock} | {event} | {player} | {team}"

    for i in valid_indices:
        listbox.insert(tk.END, event_text(i))

    def visa_bild():
        i = selected["index"]
        sek = max(0.0, float(handelser.at[i, "Filmsekund"]))
        if duration != float("inf"):
            max_sekund = max(0.0, duration - 1.0 / fps)
            sek = min(sek, max_sekund)
        cap.set(cv2.CAP_PROP_POS_MSEC, sek * 1000.0)
        ok, frame = cap.read()
        if not ok:
            image_label.configure(image="", text="Kunde inte läsa bild vid denna tidpunkt.")
            photo_ref["image"] = None
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            bild = Image.fromarray(rgb)
            lanczos = getattr(Image, "Resampling", Image).LANCZOS
            bild.thumbnail((980, 350), lanczos)
            photo = ImageTk.PhotoImage(bild)
            image_label.configure(image=photo, text="")
            photo_ref["image"] = photo
        info.configure(text=event_text(i))
        time_label.configure(text=f"Videotid: {float(handelser.at[i, 'Filmsekund']):.2f} sekunder")
        listbox.selection_clear(0, tk.END)
        pos = valid_indices.index(i)
        listbox.selection_set(pos)
        listbox.see(pos)

    def valj_lista(_event=None):
        selection = listbox.curselection()
        if selection:
            selected["index"] = valid_indices[selection[0]]
            visa_bild()

    def flytta(delta):
        i = selected["index"]
        max_sekund = max(0.0, duration - 1.0 / fps) if duration != float("inf") else duration
        ny = max(0.0, min(max_sekund, float(handelser.at[i, "Filmsekund"]) + delta))
        handelser.at[i, "Filmsekund"] = round(ny, 3)
        changed["value"] = True
        visa_bild()
        status.configure(text=f"Tiden justerad {delta:+g} sek. Ändringen är ännu inte sparad.")

    def navigera(offset):
        pos = valid_indices.index(selected["index"])
        ny_pos = max(0, min(len(valid_indices) - 1, pos + offset))
        selected["index"] = valid_indices[ny_pos]
        visa_bild()

    def spara_och_stang():
        try:
            handelser.to_csv(HANDELSFIL, index=False, sep=";", encoding="utf-8-sig")
            saved["value"] = True
            cap.release()
            root.destroy()
        except Exception as exc:
            messagebox.showerror("Kunde inte spara", str(exc), parent=root)

    def avbryt():
        if changed["value"]:
            if not messagebox.askyesno("Avbryt", "Kasta alla tidsjusteringar som inte sparats?", parent=root):
                return
        cap.release()
        root.destroy()

    for label, delta in [("−10 sek", -10), ("−5 sek", -5), ("−2 sek", -2),
                         ("+2 sek", 2), ("+5 sek", 5), ("+10 sek", 10)]:
        tk.Button(button_frame, text=label, width=10, font=("Arial", 11),
                  command=lambda d=delta: flytta(d)).pack(side="left", padx=4)

    tk.Button(nav_frame, text="◀ Föregående händelse", command=lambda: navigera(-1)).pack(side="left", padx=8)
    tk.Button(nav_frame, text="Nästa händelse ▶", command=lambda: navigera(1)).pack(side="left", padx=8)
    tk.Button(nav_frame, text="Spara och stäng", command=spara_och_stang, bg="#d8ead8").pack(side="left", padx=8)
    tk.Button(nav_frame, text="Avbryt", command=avbryt).pack(side="left", padx=8)
    listbox.bind("<<ListboxSelect>>", valj_lista)
    root.protocol("WM_DELETE_WINDOW", avbryt)

    visa_bild()
    root.mainloop()
    if saved["value"]:
        print(f"Händelsetiderna sparades i: {HANDELSFIL}")




# ============================================================
# HUVUDMENY
# ============================================================

def main():

    initiera_profiler()

    while True:

        print("\n================================")
        print("HANDBOLL OCR")
        print(f"Aktiv profil: {PROFIL_VISNINGSNAMN} ({hamta_aktiv_halvlekslangd()} min/halvlek)")
        print("================================")
        print("1. Samla träningsbilder")
        print("2. Träna och spara modeller")
        print("3. Läs en ny match")
        print("4. Visa träningsstatus")
        print("5. Välj/byta matchprofil")
        print("6. Välj spelare och hitta spelarens händelser")
        print("7. Justera händelsetider manuellt")
        print("8. Skapa highlight-video med den valda spelarens händelser")
        print("9. Hantera matchprofiler")
        print("10. Avsluta")
        print("================================")

        val = input(
            "\nVälj alternativ: "
        ).strip()

        try:

            if val == "1":
                samla_traningsdata()

            elif val == "2":
                trana_modeller()

            elif val == "3":
                las_ny_match()

            elif val == "4":
                visa_status()

            elif val == "5":
                valj_matchprofil()

            elif val == "6":
                hitta_spelarhandelser()

            elif val == "7":
                justera_handelsetider()

            elif val == "8":
                skapa_spelar_highlights()

            elif val == "9":
                hantera_matchprofiler()

            elif val == "10":
                print("Avslutar.")
                break

            else:
                print("Ogiltigt val.")

        except Exception as e:

            cv2.destroyAllWindows()

            print("\nETT FEL UPPSTOD:")
            print(e)


if __name__ == "__main__":
    main()
