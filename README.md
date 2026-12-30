# Tiny AI per la classificazione Raman su STM32

[Guida da stampare (PDF)](docs/Guida_test_STM32N6_ISPU_IT.pdf) · [English documentation](docs/README_EN.md) · [Risultati](#risultati-delle-prove) · [Risoluzione dei problemi](#risoluzione-dei-problemi)

Il progetto classifica spettri Raman nelle tre classi **TEP, DIMP e DMMP**. Questa guida usa il [modello Linear Softmax INT8 già addestrato](artifacts/models/raman_linear_softmax_int8.tflite). Il PC invia alle schede gli spettri registrati e confronta le predizioni con le etichette del dataset e con i risultati locali.

Puoi eseguire le prove in locale senza Developer Cloud, servizi STM32 Model Zoo o un nuovo addestramento. Per i test bastano i file del dataset. Non servono campioni chimici o uno spettrometro.

## Da dove iniziare

**Parti con le schede scollegate.** Segui [Ambiente Python](#ambiente-python) e [Dati e verifica locale](#dati-e-verifica-locale). Se vuoi provare solo il modello sul PC, fermati al passo 6. Per le misure sulle schede, completa [Strumenti ST](#strumenti-st) e [Percorsi degli eseguibili](#percorsi-degli-eseguibili), poi scegli una prova.

| Prova | Materiale da preparare | Percorso |
| --- | --- | --- |
| **A · STM32N6570-DK** | Discovery e cavo USB-C dati per ST-LINK | [Collegamento](#prova-a-con-stm32n6570-dk) → [Loader N6](#configurazione-del-loader-n6) → [332 ingressi e controllo di 6 predizioni](#inferenza-su-stm32n6) |
| **B · ISPU LSM6DSO16IS** | X-NUCLEO-IKS4A1 e una NUCLEO-F401RE (Mini-B) oppure una NUCLEO-U575ZI-Q (Micro-B), con il relativo cavo USB dati | [Montaggio](#prova-b-con-ispu-lsm6dso16is) → [Firmware](#preparazione-del-firmware-ispu) → [6 predizioni a 10 MHz](#inferenza-sulla-ispu) |

Le due prove sono indipendenti. **Collega una sola scheda alla volta.** Nella prova B il Nucleo fa da ponte e il sensore esegue l'inferenza. Il sensore inerziale non acquisisce spettri Raman.

> [!WARNING]
> **Prima di programmare**, conserva il progetto e le immagini necessarie al ripristino. Il caricamento sulla Discovery può modificare la flash esterna. Sul Nucleo la programmazione sostituisce il firmware presente.

Il modello sceglie sempre una delle tre classi. Non identifica sostanze sconosciute e non stima concentrazioni. I risultati sperimentali non qualificano il sistema per decisioni operative, mediche, ambientali o di sicurezza.

## Ambiente Python

### 1. Scegli il terminale

- **Windows 10/11 a 64 bit.** Installa [Git per Windows](https://git-scm.com/downloads/win) e [Python 3.12](https://www.python.org/downloads/). Abilita il launcher `py` durante l'installazione. Apri PowerShell nativo. Per la parte hardware usa gli eseguibili Windows e i blocchi PowerShell.
- **macOS Apple Silicon.** Installa Python 3.12 e gli strumenti da riga di comando di Xcode con `xcode-select --install` se mancano Git, Make o il compilatore C. Usa Terminale.
- **Linux.** Installa Git, Python 3.12 con `venv`, GNU Make e un compilatore C. Su Ubuntu 24.04 puoi usare `sudo apt install git python3.12-venv build-essential`.

### 2. Crea una copia dedicata

Scegli una cartella scrivibile, con percorso breve e senza spazi. Apri lì il terminale. Esegui una riga per volta. Se un comando fallisce, risolvi l'errore prima di continuare.

```text
git clone https://github.com/andreaspagnolo/tiny_ai_for_chemical_dangerous_weapon_gas_classification.git raman
cd raman
git rev-parse --short HEAD
```

Annota il commit stampato dall'ultimo comando nella [scheda di prova](#scheda-di-prova). Da qui in avanti lavora nella cartella `raman`, dove si trovano [Makefile](Makefile) e [requirements.txt](requirements.txt).

Per seguire questo README resta su `main`. Il [PDF](docs/Guida_test_STM32N6_ISPU_IT.pdf) e il suo [sorgente Markdown](docs/Guida_test_STM32N6_ISPU_IT.md) descrivono il [codice della revisione `453e2fb`](https://github.com/andreaspagnolo/tiny_ai_for_chemical_dangerous_weapon_gas_classification/tree/453e2fbe96e65650abde7f2ce6d76474165f56b9).

### 3. Crea e attiva un ambiente Python

Esegui solo il blocco del tuo sistema operativo. Se `.venv` esiste già con Python 3.12, salta la prima riga del blocco.

**macOS o Linux**

```bash
python3.12 -m venv .venv
. .venv/bin/activate
export MODEL_DIR=artifacts
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
$env:MODEL_DIR = "artifacts"
```

**Su tutti i sistemi**, verifica che il percorso stampato contenga `.venv` e la versione sia 3.12. Poi installa le dipendenze.

```text
python -c "import sys; print(sys.executable, sys.version)"
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pip check
```

> [!TIP]
> Se riapri il terminale, torna in `raman`, riattiva l'ambiente e ripeti le impostazioni delle variabili. Mantieni `MODEL_DIR=artifacts` per l'intera guida. La cartella `artifacts/local` appartiene a un eventuale riaddestramento.

## Dati e verifica locale

### 4. Scarica i tre file sperimentali

Apri [Mendeley Data, versione 1](https://data.mendeley.com/datasets/jtk7rv77td/1). Scarica ed estrai i file. Dentro `raman` crea la cartella con il nome esatto riportato qui sotto. Verifica che lo scompattamento non abbia creato un livello di cartelle in più.

```text
Raw Raman spectral datasets of TEP, DIMP, and DMMP/
    TEP_raw_Raman_spectra.xlsx
    DIMP_raw_Raman_spectra.xlsx
    DMMP_raw_Raman_spectra.xlsx
```

Il file simulato non serve. I fogli originali hanno licenza CC BY-NC 4.0 e vanno scaricati separatamente. Per i dettagli sulla suddivisione e sul formato dei dati consulta le [note sul dataset](docs/DATASET.md).

### 5. Prepara i campioni e verifica le predizioni

Scegli **uno** dei blocchi. Entrambi usano i tre modelli già presenti in `artifacts/models/`. Evita `make all` in questa procedura perché riaddestra e sostituisce i modelli nella cartella selezionata.

**macOS o Linux**

```bash
make test
make prepare
make export_samples
make verify
make predict
```

**Windows PowerShell** oppure comandi Python diretti su macOS e Linux

```powershell
python -m pytest tests/test_data.py tests/test_linear_softmax.py
python -m raman_stm32.cli prepare
python -m raman_stm32.linear_softmax_experiment export-samples
python scripts/verify_reproduction.py
python -m raman_stm32.linear_softmax_experiment predict
```

Il blocco Windows esegue un sottoinsieme dei test ed evita le ricette Make che richiedono una shell POSIX. La verifica del modello usa comunque tutti i 332 spettri di test.

### 6. Controlla prima di passare alle schede

| Controllo | Risultato atteso con il modello fornito |
| --- | --- |
| Divisione dei dati | 1.445 esempi di addestramento, 346 di validazione, 332 di test |
| `make verify` | 331/332 corretti, accuratezza e macro F1 del 99,70% per i tre modelli |
| `make predict` | TEP, TEP, DIMP, DIMP, DMMP, DMMP su sei esempi |
| `artifacts/samples/linear_softmax/` | `validation_data.npz` e `manifest.json` aggiornati |
| `data/processed/` | `prediction.csv` e `prediction_ground_truth.csv` per la ISPU |

> [!IMPORTANT]
> Prosegui quando leggi `Local reproduction verified on 332 test spectra`. Il 99,70% è il riferimento sul PC. Il risultato dei sei esempi è una verifica separata. Nessuno di questi comandi programma una scheda.

## Strumenti ST

### 7. Prepara il PC senza collegare le schede

Scarica i pacchetti per il sistema operativo e l'architettura del computer. Le istruzioni usano la [distribuzione ST Edge AI Core 4.1.0](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-installing-components.html) per Windows, Linux o macOS Apple Silicon. Usa componenti della stessa distribuzione per generare il codice e caricarlo.

| Software | Per quale prova | Operazione |
| --- | --- | --- |
| [ST Edge AI Core](https://www.st.com/en/development-tools/stedgeai-core.html) | A e B | Apri l'installer. Seleziona **STM32 MCU** e **ST Neural-ART** per A, **ISPU** per B. Annota la cartella che contiene `Utilities` e `Projects`. |
| [STM32CubeProgrammer](https://www.st.com/en/development-tools/stm32cubeprog.html) | A e B | Installa una versione con supporto STM32N6 e le utilità ST-LINK. Localizza `STM32_Programmer_CLI` nella cartella `bin`. |
| [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html) | A | Installa una versione compatibile con N6 (almeno 1.15.1), con GNU Arm Embedded, Make e ST-LINK GDB Server. Individua la cartella con `plugins`. |
| [ISPU Toolchain](https://www.st.com/en/development-tools/ispu-toolchain.html) | B | Installa la versione **1.5.0 o successiva**. Individua la cartella `bin` che contiene `stred-gcc` e `ispu_gen`. |
| GNU Make | A e B | Verifica `make --version`. Su Windows puoi aggiungere al PATH la cartella del `make.exe` di CubeIDE. Per B deve essere disponibile anche eseguendo lo script Python. |

Scegli una cartella scrivibile per Core. Se manca un componente, apri `maintenancetool` nell'installazione e aggiungilo. Per questa guida il loader usa i programmi di CubeIDE da terminale. Non devi creare un progetto nell'IDE né generare codice con CubeMX.

### 8. Abilita il collegamento USB

**Windows.** Prima di collegare la F401RE installa il driver [STSW-LINK009](https://www.st.com/en/development-tools/stsw-link009.html) se non è già presente. Per STLINK-V3 verifica in Gestione dispositivi che siano riconosciute le interfacce di debug e porta COM. Installa il driver ST se necessario.

**Ubuntu.** Segui il [manuale di CubeProgrammer, installazione Linux](https://www.st.com/resource/en/user_manual/dm00403500-stm32cubeprogrammer-software-description-stmicroelectronics.pdf#page=13). Installa `libusb-1.0-0-dev` e copia le regole ST da `Driver/rules/` del pacchetto in `/etc/udev/rules.d/` con i privilegi richiesti. Ricarica le regole o riavvia. Per la seriale controlla il gruppo proprietario del dispositivo. Su Ubuntu è spesso `dialout`. Dopo un cambio di gruppo esci dalla sessione e rientra.

**macOS.** Autorizza l'accessorio USB se richiesto. Per un'app in formato `.app` usa **Mostra contenuto pacchetto** per trovare gli eseguibili reali.

> Se devi eseguire solo la prova B, puoi saltare CubeIDE quando hai già GNU Make e usi il firmware ponte precompilato.

## Percorsi degli eseguibili

### 9. Imposta le variabili nella sessione attiva

**Sostituisci i percorsi di esempio** con quelli trovati durante [l’installazione degli strumenti ST](#strumenti-st). La radice di Core contiene `Utilities`. `STEDGEAI_PATH` e `STM32_PROGRAMMER_CLI` indicano file eseguibili. `ISPU_TOOLCHAIN_BIN` indica una cartella. Per la sola prova A ometti le righe relative alla toolchain ISPU.

**macOS o Linux** · Prima imposta la radice e trova l'eseguibile della tua installazione.

```bash
export STEDGEAI_CORE_DIR="/percorso/STEdgeAI/4.1"
find "$STEDGEAI_CORE_DIR/Utilities" -type f -name stedgeai
```

Incolla il percorso trovato nella prima riga del blocco seguente. L'esempio è per Linux. Su Apple Silicon usa il percorso per Mac, ad esempio in `macarm`.

```bash
export STEDGEAI_PATH="$STEDGEAI_CORE_DIR/Utilities/linux/stedgeai"
export STM32_PROGRAMMER_CLI="/percorso/STM32CubeProgrammer/bin/STM32_Programmer_CLI"
export PATH="$(dirname "$STEDGEAI_PATH"):$PATH"
export ISPU_TOOLCHAIN_BIN="/percorso/ISPU-Toolchain/bin"
export PATH="$ISPU_TOOLCHAIN_BIN:$PATH"
"$STEDGEAI_PATH" --version
test -x "$STM32_PROGRAMMER_CLI" && echo "Programmer OK"
make --version
```

**Windows PowerShell** · Inserisci i percorsi con le virgolette anche se contengono spazi.

```powershell
$env:STEDGEAI_CORE_DIR = "C:\ST\STEdgeAI\4.1"
$env:STEDGEAI_PATH = "$env:STEDGEAI_CORE_DIR\Utilities\windows\stedgeai.exe"
$env:STM32_PROGRAMMER_CLI = "C:\percorso\bin\STM32_Programmer_CLI.exe"
$env:ISPU_TOOLCHAIN_BIN = "C:\percorso\ISPU-Toolchain\bin"
$env:Path = "$env:ISPU_TOOLCHAIN_BIN;$env:Path"
& $env:STEDGEAI_PATH --version
Test-Path $env:STM32_PROGRAMMER_CLI
make --version
```

Se manca Make, usa `$env:Path = "C:\percorso\cartella-di-make;$env:Path"` e riprova. Controlla che il nome dell'eseguibile sia `make.exe`.

### 10. Scegli quale scheda montare

Verifica che compaiano le versioni di ST Edge AI Core e GNU Make e che il controllo di CubeProgrammer restituisca `Programmer OK` o `True`. Se hai già definito `STEDGEAI`, controlla che punti allo stesso eseguibile di `STEDGEAI_PATH`.

1. A scheda spenta segui [A1–A3 per la Discovery](#prova-a-con-stm32n6570-dk) oppure [B1–B2 per il Nucleo con espansione](#prova-b-con-ispu-lsm6dso16is).
2. Quando il LED di alimentazione si accende, completa i [controlli USB 11–13](#verifica-st-link-e-porta-seriale) qui sotto.
3. Riprendi da [A4 per la Discovery](#configurazione-del-loader-n6) oppure da [B3 per il Nucleo](#preparazione-del-firmware-ispu).

## Verifica ST-LINK e porta seriale

**Esegui questi controlli a ogni cambio di scheda**, dopo aver controllato i ponticelli e collegato il cavo dati. La connessione **SWD** serve a programmare il microcontrollore. La **porta seriale virtuale** serve a scambiare i dati. Entrambe passano per il cavo USB ST-LINK.

### 11. Identifica la sonda

1. Lascia collegato solo il dispositivo da provare. Usa un cavo dati diretto al computer. Aspetta che il sistema abbia finito di riconoscerlo.
2. Avvia STM32CubeProgrammer. Seleziona **ST-LINK** nel selettore dell'interfaccia, aggiorna la lista e annota il numero di serie della sonda. Se vedi più sonde, scollega quelle estranee.
3. Controlla il firmware ST-LINK. Se il programma richiede un aggiornamento, usa **Firmware upgrade** o [STSW-LINK007](https://www.st.com/en/development-tools/stsw-link007.html). Segui la procedura senza interrompere l'alimentazione. Al termine riconnetti la scheda e aggiorna la lista.
4. Seleziona **SWD**, lascia la frequenza iniziale proposta e premi **Connect**. Controlla la famiglia del dispositivo, N6 per la Discovery oppure F4/U5 per il Nucleo. Se viene chiesto di cancellare o sbloccare il chip, annulla e verifica la configurazione della scheda.
5. Premi **Disconnect** e chiudi CubeProgrammer. Chiudi anche le sessioni di debug, i monitor seriali e MEMS Studio.

### 12. Identifica la porta virtuale

| Sistema | Dove cercare | Esempio |
| --- | --- | --- |
| Windows | Gestione dispositivi → Porte (COM e LPT) → STLink Virtual COM Port | `COM7` |
| Linux | `ls /dev/ttyACM*` e, se disponibile, `ls -l /dev/serial/by-id/` | `/dev/ttyACM0` |
| macOS | `ls /dev/cu.usbmodem*` | `/dev/cu.usbmodem1103` |

In caso di dubbio confronta la lista prima e dopo il collegamento, **prima** di caricare l'applicazione. Non aprire la porta con un terminale seriale durante la prova.

### 13. Controlla la sonda da terminale

**macOS o Linux**

```bash
"$STM32_PROGRAMMER_CLI" -l
```

**Windows PowerShell**

```powershell
& $env:STM32_PROGRAMMER_CLI -l
```

> [!IMPORTANT]
> Il numero di serie deve coincidere con quello mostrato da CubeProgrammer. Se il PC vede solo la sonda, verifica alimentazione e cavo prima di procedere.

**Riprendi la prova** → [A4 · Configura il loader N6](#configurazione-del-loader-n6) oppure [B3 · Prepara il firmware ISPU](#preparazione-del-firmware-ispu).

---

## Prova A con STM32N6570-DK

### A1. Prepara la Discovery a scheda spenta

Occorrono una **STM32N6570-DK**, un cavo USB dati con connettore USB-C lato scheda e una porta USB del computer in grado di alimentarla. Non occorre il Nucleo. Rimuovi alimentazioni esterne e altri collegamenti USB prima di cambiare i ponticelli.

**PC → cavo USB dati → CN6 / STLINK-V3EC → STM32N6570-DK**

### A2. Controlla la serigrafia

Individua le sigle sulla scheda. Puoi ingrandire la [foto della Discovery con i riferimenti ST](https://www.st.com/resource/en/user_manual/dm01140924.pdf#page=6) e la [figura 8 del manuale UM3300](https://www.st.com/resource/en/user_manual/um3300-discovery-kit-with-stm32n657x0-mcu-stmicroelectronics.pdf#page=14). Se la revisione è diversa, conferma le sigle nel suo manuale prima di alimentare.

| Riferimento | Posizione da usare | Funzione |
| --- | --- | --- |
| `JP2` | Ponticello sui pin **1–2**, scritta **5V_STLK** | Alimentazione dal cavo ST-LINK |
| `SW1` / `BOOT1` | **ON** | Seleziona lo sviluppo in RAM, DEV BOOT |
| `SW2` / `BOOT0` | **OFF** | Posizione consigliata. Con BOOT1 attivo è indifferente |
| `CN6` | **USB-C ST-LINK** | Alimentazione, programmazione e seriale |

### A3. Alimenta e verifica

1. Controlla che il ponticello copra solo i due pin della coppia scelta. Lascia gli altri ponticelli nelle posizioni di fabbrica.
2. Inserisci il cavo in **CN6** e poi nel PC. Lascia libera la porta USER USB1 `CN18`. Verifica che si accenda **LD5**, il LED dell'alimentazione a 5 V.
3. Usa una porta con alimentazione adeguata. Il [manuale ST](https://www.st.com/resource/en/user_manual/um3300-discovery-kit-with-stm32n657x0-mcu-stmicroelectronics.pdf#page=14) indica una richiesta di 2 A alla fine del riconoscimento USB. Se la scheda si riavvia o sparisce dal PC, scollegala e controlla porta e cavo.
4. Se hai modificato gli interruttori dopo l'accensione, togli e ridai alimentazione prima di caricare l'applicazione.
5. Completa la [verifica ST-LINK e porta seriale](#verifica-st-link-e-porta-seriale) e torna ad [A4](#configurazione-del-loader-n6). Annota il numero di serie ST-LINK e la porta virtuale. Lasciala libera per la validazione.

> [!IMPORTANT]
> CubeProgrammer deve riconoscere il dispositivo STM32N6. In DEV BOOT non serve che si avvii la demo sul display. Non modificare la configurazione di sicurezza o gli option byte per questa prova.

## Configurazione del loader N6

### A4. Individua il progetto di validazione

Apri la cartella indicata da `STEDGEAI_CORE_DIR`. Verifica che ci siano entrambi i percorsi indicati sotto. In caso contrario completa l'installazione dei componenti STM32 MCU e Neural-ART della stessa versione.

```text
Utilities/scripts/N6_scripts/n6_loader.py
Projects/STM32N6570-DK/Applications/NPU_Validation/armgcc/Makefile
```

Il programma `n6_loader.py` copia i file generati nel progetto ST, compila il firmware e avvia l'applicazione. Assicurati che l'installazione di prova sia scrivibile e che il progetto ST non contenga modifiche da preservare.

### A5. Imposta il compilatore e gli strumenti

1. In `Utilities/scripts/N6_scripts/` conserva una copia dell'eventuale `config.json` originale. Apri il file con un editor di testo oppure crealo accanto al loader.
2. Se usi CubeIDE, sostituisci il percorso nell'esempio con quello assoluto della cartella dell'IDE contenente `plugins`. Usa **barre normali** anche su Windows. Su macOS cerca `plugins` all'interno del pacchetto dell'applicazione.
3. Imposta la modalità GCC. Rimuovi eventuali percorsi di esempio rimasti attivi che puntano a versioni diverse.

```json
{
  "compiler_type": "gcc",
  "cubeide_path": "C:/ST/STM32CubeIDE_1.xx.x/STM32CubeIDE"
}
```

Se il rilevamento automatico fallisce, aggiungi nel medesimo oggetto JSON i campi necessari, separandoli con virgole. Cerca i file nei plugin di CubeIDE e nella cartella di CubeProgrammer.

| Campo | Valore da indicare |
| --- | --- |
| `gcc_binary_path` | Cartella `bin` che contiene `arm-none-eabi-gcc` e GDB |
| `gdb_server_path` | Cartella contenente `ST-LINK_gdbserver` |
| `objcopy_binary_path` | Percorso completo di `arm-none-eabi-objcopy` |
| `cubeProgrammerCLI_binary_path` | Percorso completo di `STM32_Programmer_CLI` |
| `make_binary_path` | Percorso completo di GNU Make |

### A6. Controlla la configurazione del progetto

Il flusso standard usa il progetto incluso, senza un file personalizzato `config_n6l.json`. Se la tua installazione ne usa uno, verifica `project_path`, la configurazione `N6-DK` e il percorso previsto per il `network.c` che verrà generato al passo A7. Mantieni `skip_external_flash_programming` e `skip_ram_data_programming` su `false`.

Vedi la [guida ST al loader N6 e ai due file di configurazione](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-neural-art-getting-started.html). Torna nella cartella `raman` prima di continuare.

## Inferenza su STM32N6

### A7. Prova il codice C sul PC e genera la rete

**macOS o Linux**

```bash
make validate_host_c
make analyze
make generate
```

**Windows PowerShell** · Mantieni aperta questa sessione per i passi successivi.

```powershell
$st = $env:STEDGEAI_PATH
$m = "artifacts/models/raman_linear_softmax_int8.tflite"
$v = "artifacts/samples/linear_softmax/validation_data.npz"
$n6 = @("--target","stm32n6","-m",$m,"--no-workspace")
& $st validate @n6 --classifier -vi $v --mode host -o artifacts/validate_host_c
& $st analyze @n6 --st-neural-art -o artifacts/analysis
New-Item -ItemType Directory -Force artifacts/application
& $st generate @n6 --st-neural-art -o artifacts/application/st_ai_output
```

La prova host usa i kernel CPU sul computer. Esamina `artifacts/validate_host_c/` per il confronto con TFLite e `artifacts/analysis/` per le stime di memoria. Verifica la [destinazione Neural-ART](https://dev.st.com/edge-ai-docs/general/latest/en/docs/tutorials/how-to-validate-neural-networks-on-stm32n6.html) nel report di generazione. Cerca `network.c`, `network_c_info.json` e gli inizializzatori prodotti in `artifacts/application/st_ai_output/`.

### A8. Programma la Discovery

> [!WARNING]
> **Questo passo programma la Discovery.** Controlla sonda e DEV BOOT. Il loader può riscrivere i pesi nella flash esterna. Non scollegare o resettare la Discovery durante il caricamento o tra il caricamento e il test.

**macOS o Linux** · `make run` ripete la generazione e avvia il loader.

```bash
make run
```

**Windows PowerShell** · Il loader cerca `st_ai_output` nella cartella corrente.

```powershell
$loader = "$env:STEDGEAI_CORE_DIR\Utilities\scripts\N6_scripts\n6_loader.py"
Push-Location artifacts/application
python $loader --build-config N6-DK
Pop-Location
```

### A9. Misura senza togliere alimentazione

Attendi la conferma di compilazione, programmazione e avvio. In caso di errore fermati. Con una sola scheda usa il rilevamento automatico a 921600 baud. Per forzare la porta sostituisci `serial:921600` con `serial:COM7:921600` o `serial:/dev/ttyACM0:921600` usando il nome reale.

**macOS o Linux**

```bash
make validate_target DESC=serial:921600
make verify_target
```

**Windows PowerShell**

```powershell
$opt = @("--mode","target","--st-neural-art","-d","serial:921600")
& $st validate @n6 --classifier -vi $v @opt -o artifacts/validate_target
python scripts/verify_stm32n6_prediction.py --model-dir artifacts
```

Cerca `STM32N6 physical inference verified: 6/6`. Controlla separatamente il report sui **332 ingressi** e [registra i risultati](#risultati-delle-prove).

L'applicazione di test è in RAM. Dopo uno spegnimento o reset riparti da [A8](#a8-programma-la-discovery). A prova terminata scollega il cavo prima di ripristinare i jumper. Questo non ripristina i dati sovrascritti in flash.

[Torna all’indice](#da-dove-iniziare) · [Passa alla prova B](#prova-b-con-ispu-lsm6dso16is)

---

## Prova B con ISPU LSM6DSO16IS

### B1. Scegli una scheda ponte

Serve **un solo Nucleo** fra i due elencati e una **X-NUCLEO-IKS4A1**, che integra il sensore LSM6DSO16IS. Se hai appena provato la Discovery, termina il test e scollegala. Controlla il codice della scheda e la revisione stampati sul circuito.

**PC → USB ST-LINK del Nucleo → connettori Arduino → IKS4A1 → ISPU**

| Scheda | USB per il PC | Impostazioni con alimentazione da ST-LINK |
| --- | --- | --- |
| [NUCLEO-F401RE, MB1136](https://www.st.com/resource/en/user_manual/dm00105823-nucleo-f401re-user-manual-stmicroelectronics.pdf#page=12) | `CN1` Mini-B | `JP1` aperto, `JP5` su U5V, `JP6` IDD chiuso, entrambi i ponticelli `CN2` su NUCLEO. |
| [NUCLEO-U575ZI-Q, MB1549](https://www.st.com/resource/en/user_manual/um2861-stm32u575ziq-nucleo-64-board-mb1549-stmicroelectronics.pdf#page=7) | `CN1` Micro-B | `JP1` aperto, `JP2` chiuso, `JP4` 1–2 a 3,3 V, `JP5` chiuso, `JP6` 1–2 su 5V_STLK. `JP7` e `JP8` aperti. |

> [!IMPORTANT]
> **Se hai un'altra espansione.** Fermati prima del montaggio. Sulle IKS01A3 e IKS02A1 servono un adattatore adatto e una diversa selezione INT2. La IKS5A1 integra un altro modello di sensore. Consulta le [combinazioni ammesse dal firmware ST](https://github.com/STMicroelectronics/st-mems-ispu/blob/03149889edc95f0a94177be127b8cb64f7d1716a/host_firmware/nucleo_ispu_stedgeai_validate/README.md).

### B2. Configura la X-NUCLEO-IKS4A1

1. **Scollega tutte le alimentazioni.** Appoggia le schede su una superficie isolante. Individua `J4` e `J5` sull'espansione. Le sigle dei jumper del Nucleo nella tabella riguardano la sola scheda di base.
2. Usa la configurazione **I²C standard, Mode 1** della [figura 3 del manuale UM3239](https://www.st.com/resource/en/user_manual/um3239-getting-started-with-the-xnucleoiks4a1-motion-mems-and-environmental-sensor-expansion-board-for-stm32-nucleo-stmicroelectronics.pdf#page=5). Su **J4** collega le coppie **1–2 e 11–12**. Ripeti su **J5**. Lascia invariati i ponti di saldatura di fabbrica.
3. Lascia lo zoccolo **DIL24 vuoto**. Il sensore è già montato. Un secondo sensore con lo stesso indirizzo I²C può impedire il funzionamento. Sulla IKS4A1 il segnale INT2 per la misura del tempo è già instradato.
4. Allinea i quattro gruppi di pin dell'espansione ai connettori Arduino UNO R3 del Nucleo. Controlla che `3V3`, `GND`, `A0` e i pin digitali combacino. Sul Nucleo grande usa la sezione compatibile Arduino. Verifica che nessuna fila sia spostata o piegata. Premi uniformemente senza forzare.

**Controllo dei quattro ponticelli prima del collegamento USB** · Leggi i numeri dei pin sulla scheda e nella figura ST. “Chiuso” indica un ponticello sulla coppia.

| Connettore | 1–2 | 3–4 | 5–6 | 7–8 | 9–10 | 11–12 |
| --- | --- | --- | --- | --- | --- | --- |
| J4 · SDA | **Chiuso** | Aperto | Aperto | Aperto | Aperto | **Chiuso** |
| J5 · SCL | **Chiuso** | Aperto | Aperto | Aperto | Aperto | **Chiuso** |

**Collegamento USB.** Collega il cavo dati alla porta **CN1 ST-LINK del Nucleo**, poi al PC. L'espansione riceve alimentazione dai connettori. Verifica che si accenda **LD3 rosso sulla F401RE** o **LD5 verde sulla U575ZI-Q**. Se sulla U575ZI-Q si accende [LD6 rosso](https://www.st.com/resource/en/user_manual/um2861-stm32u575ziq-nucleo-64-board-mb1549-stmicroelectronics.pdf#page=25), scollega il cavo e controlla l'assorbimento e il montaggio. Quando l'alimentazione è regolare, completa la [verifica ST-LINK e porta seriale](#verifica-st-link-e-porta-seriale) e torna a [B3](#preparazione-del-firmware-ispu).

## Preparazione del firmware ISPU

### B3. Prepara la versione corretta dei file ST

Dalla cartella `raman` scarica il repository ST nella cartella accanto al progetto. Lo [script di validazione](scripts/ispu_validation.py) controlla la revisione esatta perché usa il binario del ponte e il modello di progetto di quella versione.

Se `../st-mems-ispu` esiste già, esegui prima `git -C ../st-mems-ispu status`. Se contiene modifiche da conservare, usa una copia di prova separata. Se la copia è pulita e dedicata ai test, ometti il clone.

```text
git clone https://github.com/STMicroelectronics/st-mems-ispu.git ../st-mems-ispu
git -C ../st-mems-ispu checkout 03149889edc95f0a94177be127b8cb64f7d1716a
git -C ../st-mems-ispu rev-parse HEAD
```

Il risultato di `rev-parse` deve essere esattamente il codice di 40 caratteri del comando `checkout`.

### B4. Verifica gli eseguibili

Esegui questi comandi nel terminale in cui hai [configurato i percorsi](#percorsi-degli-eseguibili). Ogni eseguibile elencato deve avere un percorso reale. Se appare `None` verifica la cartella `bin` della toolchain o la posizione di GNU Make.

```text
make --version
stred-gcc --version
python -c "import shutil; print(shutil.which('stred-objcopy'))"
python -c "import shutil; print(shutil.which('stred-objdump'))"
python -c "import shutil; print(shutil.which('stred-size'))"
python -c "import shutil; print(shutil.which('ispu_gen'))"
```

### B5. Esegui i due controlli sul PC

Per questa fase non serve ancora il firmware ponte. I comandi Python funzionano anche su Windows. Su macOS e Linux puoi usare, nello stesso ordine, `make ispu_prepare` e `make ispu_host`.

```text
python scripts/ispu_validation.py prepare
python scripts/ispu_validation.py host
```

| Fase | Cosa deve comparire |
| --- | --- |
| `prepare` | `TFLite reference accuracy: 6/6`. Vengono creati l'archivio con le etichette, il riferimento e il manifest. |
| `host` | `ISPU host accuracy against ground truth: 6/6`. ST Edge AI Core esegue il codice C sul PC. |

> [!IMPORTANT]
> **Prima del flash.** Accertati che esista `artifacts/prediction_st_ispu/host/prediction_results.json`. Se il modello o i dati cambiano, ripeti entrambi i passaggi. Lo script confronta gli identificativi dei file per evitare di mescolare prove diverse.

Il [template ufficiale di validazione](https://github.com/STMicroelectronics/st-mems-ispu/tree/03149889edc95f0a94177be127b8cb64f7d1716a/examples/ism330is_lsm6dso16is/template_stedgeai_validate) usa il dispositivo `imu_22`. La parte su scheda viene compilata nel passo B7.

## Inferenza sulla ISPU

### B6. Scrivi il firmware ponte una volta

Il firmware trasforma il Nucleo in un ponte fra il PC e il sensore. Se sulla stessa scheda è già caricato il ponte ST della revisione indicata, passa a [B7](#b7-carica-la-rete-ed-esegui-le-sei-inferenze). In caso di dubbio confronta il binario usato con i [binari ST della versione fissata](https://github.com/STMicroelectronics/st-mems-ispu/tree/03149889edc95f0a94177be127b8cb64f7d1716a/host_firmware/nucleo_ispu_stedgeai_validate/binary).

> [!WARNING]
> **Questo passo sostituisce il firmware del Nucleo.** Scollega gli altri ST-LINK. Controlla la sigla del Nucleo e conserva il firmware precedente. Lo script usa la sonda di indice 0 e scrive a `0x08000000`. Esegui una sola delle due alternative.

**Solo per NUCLEO-F401RE**

```text
python scripts/ispu_validation.py flash --board nucleo-f401re --ispu-repository ../st-mems-ispu
```

**Solo per NUCLEO-U575ZI-Q**

```text
python scripts/ispu_validation.py flash --board nucleo-u575zi-q --ispu-repository ../st-mems-ispu
```

Attendi il completamento di CubeProgrammer e il messaggio `ISPU validation bridge flashed`. Se appare un errore, leggi `artifacts/prediction_st_ispu/bridge_flash.log` e fermati. Verifica che la porta virtuale sia ancora disponibile e che nessun altro programma la stia usando.

### B7. Carica la rete ed esegui le sei inferenze

```text
python scripts/ispu_validation.py target --clock-mhz 10 --ispu-repository ../st-mems-ispu
python scripts/ispu_validation.py verify
```

Su macOS e Linux gli equivalenti sono `make ispu_target` e `make ispu_verify`. Non ripetere la sequenza se è già riuscita. Il primo comando seleziona il template, imposta `ispu_clock` a 10 MHz, genera il codice, compila `ispu.json` e avvia la validazione sulla ISPU. Lo script lascia a ST la ricerca della porta seriale.

### B8. Leggi il risultato

1. Controlla le sei righe. Le classi attese sono **TEP, TEP, DIMP, DIMP, DMMP, DMMP**.
2. Cerca `Physical ISPU inference verified: 6/6`. Deve esserci accordo con il PC e con le etichette vere.
3. Registra la massima differenza dei punteggi e la durata osservata in ms per campione a **10 MHz**. Il tempo deve essere positivo e finito. Il verificatore non impone una latenza prefissata.

Conserva i file della prova prima di ripeterla. Una nuova esecuzione può sostituire i risultati precedenti. Puoi scollegare il Nucleo quando tutti i comandi sono terminati. [Compila la scheda di prova](#scheda-di-prova).

---

## Risultati delle prove

### Come leggere i due test

**STM32N6.** In `artifacts/validate_target/` apri il report ST e verifica che siano stati elaborati tutti i **332** ingressi. Annota l'accuratezza del modello C su scheda rispetto alle etichette e l'accordo **X-cross** rispetto al modello originale. Sono due confronti diversi. Annota anche durata media e cicli, se riportati. Per RAM, flash e mappatura usa il report di generazione della stessa rete. [Definizione delle metriche ST](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-evaluation-report.html).

Il messaggio `STM32N6 physical inference verified: 6/6` conferma la corrispondenza degli ingressi e il controllo di **sei** righe selezionate. Per queste sei servono classi identiche a quelle corrette sul PC e scarto massimo dei punteggi **≤ 0,125**. Non estendere il risultato 6/6 agli altri 326 spettri.

**ISPU.** In `artifacts/prediction_st_ispu/` conserva `manifest.json`, `host/`, `target/`, i log di compilazione e la configurazione usata. Le sei predizioni, la durata e il clock si trovano nei risultati della prova fisica. Evita confronti diretti di tempi ottenuti con firmware, clock o condizioni diverse.

### Risoluzione dei problemi

| Sintomo | Primo controllo |
| --- | --- |
| Python non trova `raman_stm32` | Torna nella cartella `raman`, controlla che Python punti a `.venv` e ripeti l’installazione del [passo 3](#3-crea-e-attiva-un-ambiente-python). |
| Mancano i file Excel o `validation_data.npz` | Controlla il nome e la posizione dei tre file `.xlsx`. Ripeti la [preparazione dei campioni](#dati-e-verifica-locale). |
| `stedgeai` o `make` non trovato | Usa il terminale in cui hai impostato i [percorsi](#percorsi-degli-eseguibili) oppure reimpostali nella sessione attuale. Controlla le versioni. |
| ST-LINK assente o scheda che si spegne | Cavo dati, porta corretta, alimentazione e jumper a scheda scollegata. Ricontrolla driver e autorizzazioni USB. |
| Sonda visibile ma seriale assente o occupata | Rileva la porta che compare collegando la scheda. Chiudi terminali, IDE e CubeProgrammer. Lascia una sola sonda. |
| N6 non compila o non parte | Controlla `config.json`, permessi, GCC, GDB server e log. Verifica SW1 e JP2. Dopo un reset ripeti [A8](#a8-programma-la-discovery). |
| N6 non risponde o manca `network_val_io.npz` | Controlla `N6-DK` e 921600 baud. Ripeti [A9](#a9-misura-senza-togliere-alimentazione) e verifica che il report sia della prova attuale. Senza archivio non dichiarare superata la verifica. |
| ISPU non risponde o manca la durata | Controlla firmware per quel Nucleo, revisione Git, allineamento, DIL24 e INT2. Leggi `target/validation.log` e controlla il clock. |
| Risultati incoerenti | Verifica `MODEL_DIR`. Ripeti l'esportazione dei campioni e le prove con lo stesso modello. Conserva prima i log dell'errore. |

### Scheda di prova

Copia il blocco in un messaggio o in un file di testo. Scrivi «non eseguito» per le prove mancanti. Allega i report dopo aver controllato percorsi personali e dati coperti dalla licenza.

```text
Data e sistema operativo =
Commit del progetto =
Versioni di ST Edge AI Core, firmware ST-LINK e toolchain =
Schede e revisioni =
PC | risultati corretti su 332 =

A · STM32N6570-DK
Ingressi elaborati su 332 =
Accuratezza rispetto alle etichette =        X-cross rispetto a TFLite =
Verifica su 6 =                              Scarto massimo =
Tempo medio in ms =                          Cicli =

B · ISPU LSM6DSO16IS
Nucleo ed espansione =                       Clock in MHz =
PC su 6 =                                    ISPU su 6 =
Scarto massimo =                             Tempo per campione in ms =
```

## Altri comandi e documentazione

Il [Makefile](Makefile) riprende la struttura dell’[esempio ST di riconoscimento delle lettere](https://github.com/STMicroelectronics/st-mems-ispu/tree/master/model_zoo/air_written_letter_recognition). Le due operazioni seguenti sono facoltative e usano una shell macOS o Linux.

**Classificare spettri da un CSV.** Prepara un file senza intestazione con 512 intensità grezze per riga, nell’[ordine dell’asse Raman](docs/DATASET.md). Sostituisci il percorso di esempio. Aggiungi `PREPROCESSED=1` solo se hai già applicato la stessa normalizzazione, il clipping e la scalatura del progetto.

```bash
make predict INPUT_CSV=percorso/spettri.csv
```

**Riaddestrare il modello.** Dopo aver scaricato i tre file Excel, usa una cartella separata per preservare i modelli forniti. `make validate_host` misura i risultati della nuova esecuzione. `make verify` li confronta con il riferimento e può segnalare differenze se cambiano piattaforma o parametri.

```bash
make all MODEL_DIR=artifacts/local
make validate_host MODEL_DIR=artifacts/local
make verify MODEL_DIR=artifacts/local
```

Per approfondire consulta la [guida tecnica in inglese](docs/README_EN.md), il [confronto dei modelli](docs/README_EN.md#local-model-comparison), il [resoconto dell’esperimento](docs/LINEAR_SOFTMAX_EXPERIMENT.md) e la [scheda del modello](docs/LINEAR_SOFTMAX_MODEL_CARD.md).

## Licenza

Salvo diversa indicazione, il materiale originale del progetto è distribuito con [licenza CC BY-NC-SA 4.0](LICENSE.md). Software, modelli, dataset e marchi di terzi mantengono le rispettive licenze.

Copyright © 2026 Andrea Spagnolo, Danilo Pau e STMicroelectronics S.r.l.

[Torna all’indice](#da-dove-iniziare)
