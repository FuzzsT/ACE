# ACE Music Flash — Colab AIO

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FuzzsT/ACE/blob/main/ACE_Music_OneClick_V4.ipynb)

**[ONE CLICK V4 — START + URL strony](https://colab.research.google.com/github/FuzzsT/ACE/blob/main/ACE_Music_OneClick_V4.ipynb)** · [Zaawansowany notebook AIO](https://colab.research.google.com/github/FuzzsT/ACE/blob/main/ACE_Music_Colab.ipynb)

### One Click V4 (interfejs WWW)
Wybierz GPU i uruchom jedyną komórkę START. Po instalacji notebook pokazuje prywatny adres ACE z proxy Colab i panel osadzony (nowa karta może zwrócić 403 wskutek ograniczeń przeglądarki). Jeśli ACE już działa, ponowne START pokazuje istniejący panel bez restartu.

**Fast restart:** `PERSIST_MODELS` i `PERSIST_COMPILE_CACHE` są domyślnie włączone w One Click. Za pierwszym razem zezwól na montowanie prywatnego Google Drive i zapewnij miejsce na modele (ok. 12 GiB dla INT4 ze sprawdzonego odczytu) oraz dodatkowy cache. Wagi są zachowywane w `MyDrive/ACE-Flash/models`; archiwum kompilacji vLLM/TorchInductor jest zapisywane po pomyślnym starcie i odtwarzane lokalnie przy zgodnym profilu, wersji i GPU. Nie udostępniaj tego folderu obcym (cache zawiera kod wykonywalny). Zależności i rozgrzewkę nadal może być trzeba wykonać, a inny GPU/driver/wersja może wymusić ponowną kompilację. Przy braku miejsca wyłącz odpowiednią opcję. Nie jest to gwarancja określonego czasu startu. Web UI używaj tylko w uprawnionym środowisku, np. planie Colab z dodatnim saldem compute units. W bezpłatnej sesji zarządzanej korzystaj z formularzy AIO, zgodnie z [FAQ Colab](https://research.google.com/colaboratory/faq.html).

Niezależna integracja z [ACE Music V1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash), nie fork zawierający wagi. Notebook pobiera najnowsze stabilne wydanie z GitHub, klonuje odpowiadający mu tag, sprawdza SHA256 natywnej paczki Linux i instaluje oficjalne środowisko uv (bez zmieniania Pythona Colab). Następnie pobiera tylko wymagane checkpointy. W dniu przygotowania aktualne wydanie upstream to v0.4.1.

## Start

1. Otwórz notebook i ustaw **GPU** w typie środowiska wykonawczego (T4, L4, A100, H100 zgodnie z dostępnością).
2. Uruchom komórki 1–4 (konfiguracja, klon/CLI, modele, start). Za pierwszym razem instalacja i pobieranie mogą potrwać. Model i runtime potrzebują kilkudziesięciu GB wolnego miejsca.
3. W komórce 5 wpisz własny opis muzyki, opcjonalne oryginalne słowa, długość, format i seed, po czym uruchom. Plik i odtwarzacz pojawią się w notebooku.
4. Opcjonalnie zapisz modele/wyniki na własnym Google Drive, uruchom benchmark lub udostępniony przez Colab panel WWW (tylko jeśli warunki sesji na to pozwalają). Nie wykorzystujemy publicznych tuneli.
5. Zatrzymaj usługę, aby zwolnić GPU. Pliki w `/content` znikną po usunięciu sesji.

## Aktualizacja V2 — inspiracje ze Smart Video Studio

- Ręczny `stream-int4` (min. 12 GiB wolnego VRAM) pozwala porównać szybszy streaming z domyślnym T4 staged; OOM podczas startu może przełączyć na safe-int4.
- `CUDA_MODULE_LOADING=LAZY`, ograniczona domyślna liczba wątków CPU i cache TorchInductor kluczowany przez commit upstream i compute capability.
- `COMPILE_MODE`: upstream-auto, eager, compile; opcjonalny test A/B z warmupem i identycznym promptem/seedem. Raport nie wymusza automatycznego wyboru ani nie potwierdza, że wewnętrzny compiler nie przeszedł na eager.
- Telemetria nvidia-smi tylko na wybranej karcie: liczba próbek, szczyt GPU/VRAM, czas i heartbeat podczas milczenia logu. Nie jest to procent ukończenia utworu. Każda próba ma świeży log (stary OOM nie uruchamia fallbacku).
- Celowo nie wymuszamy TF32 na T4, nie kopiujemy Real-ESRGAN/NVENC/channels_last z modeli wideo ani globalnego eksperymentalnego alokatora (ryzyko konfliktu z vLLM).

## Colab Fast Auto — test wydajności

One Click domyślnie wybiera **fast-auto**: GPU-first INT4 staged na SM75+ z ≥13 GiB wolnego VRAM (T4 i inne karty poniżej 16 GiB), pełny INT4 streaming na SM80+ przy ≥16 GiB; przy mniejszej pamięci profile oszczędne. Na L4/H100 można ręcznie wypróbować **fast-fp8** (SM89+, ≥16 GiB wolnego VRAM); to eksperyment, nie zmierzony zysk. A100 nie ma natywnego FP8. **high-bf16** pozostaje wyborem precyzji, a **auto** zachowuje dotychczasowe profile. DSpark jest opcjonalny i nie jest włączany w ciasnej pamięci. 

Oficjalny [benchmark ACE v0.4.1](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.1/docs/RESULTS.md) dla A100 40 GB, INT4, bez partytury, raportuje 39,3 s dla utworu o średniej długości 198 s; to wynik upstream na jego sprzęcie, nie wynik Colab. W Studio → Performance profile można porównać tryby na otrzymanym GPU. Nie wymuszamy FlashAttention, TensorRT, TF32 na T4 ani nie instalujemy niezgodnych wersji CUDA. Dodatkowe modele encoder/SheetSage2 nie przyspieszają generowania; wyłącz je, jeśli nie są potrzebne i brakuje miejsca. Zachowujemy cache na prywatnym Dysku, a zmiana profilu/GPU może oznaczać nowy warmup.

## Profile

| GPU / pamięć dostępna | Profil | Strategia |
|---|---|---|
| T4 / SM75+ z ≥13 GiB wolnego | gpu-first-int4 | LM INT4 staged, DiT i dekoder GPU-resident podczas audio, tylko enkodery tekstu parkowane |
| T4 / SM75, <13 GiB wolne | safe-int4 | LM INT4 FP16 staged, low VRAM i półprecyzyjny dekoder |
| ≥12 GiB wolne, test ręczny | stream-int4 | LM INT4, niskie VRAM, streaming; wynik porównaj z staged |
| L4 / A10 / inne z 16–<24 GiB wolne | balanced-int8 | LM INT8, streaming |
| A100 / H100 / inne SM80+ z ≥24 GiB wolne | high-bf16 | LM BF16, streaming |

To **konserwatywne profile startowe**, nie zmierzony benchmark ani obietnica zgodności każdej wersji sterownika/vLLM. Przed Ampere wykorzystany jest upstreamowy przełącznik `ACEMUSIC_VLLM_DTYPE=float16`. Nie zmieniamy sprzętowych ograniczeń CUDA. Obsługa SM75 wymaga wersji vLLM/PyTorch, która rzeczywiście wspiera T4; przy błędzie notebook zachowuje log i nie udaje sukcesu. Tryb staged oddziela generowanie tokenów i syntezę audio. Jeśli profil wyższy faktycznie wyczerpie pamięć, można przejść na safe-int4. Wagi DiT i dekodera nie są kwantyzowane jak LM.

### Dodatki

- opcjonalna DSpark (nie na safe-int4), oficjalny encoder audio i SheetSage2/MERT;
- profil wydajności i logi instalacji, uruchamiania i generacji;
- zapis FLAC/WAV/MP3/OGG/M4A/Opus oraz opcjonalna partytura;
- brak płatnego API, automatycznego zakupu kredytów lub uploadu prywatnego materiału;
- manifest tagu, commitu, SHA256 paczki i profilu do odtwarzalności.

Instalacja modeli zależy od dostępności Hugging Face / ModelScope i licencji wag. Używaj oryginalnych promptów i tekstów albo materiałów, które masz prawo przetwarzać.

## Źródła i licencje

Kod upstream [Apache-2.0](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE); wagi [ACE Music V1 Flash Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE), a modele dodatkowe mają oddzielne ograniczenia. Notebook nie redystrybuuje wag ani binariów. [Instalacja i GPU](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/INSTALL.md) · [CLI](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/skills/acemusic/references/cli.md) · [profile sprzętowe](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/skills/acemusic/references/service.md).

### Diagnostyka Colab: `Host not allowed`

ACE chroni API przez weryfikację Host/Origin. One Click pobiera prywatny URL z oficjalnego `google.colab.kernel.proxyPort`, dopuszcza wyłącznie dokładny host tej sesji przez [`ACEMUSIC_ALLOWED_HOSTS`](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.1/docs/API.md) i sprawdza jego odpowiedź na `/api/identity` przed pokazaniem panelu. Jeśli stary serwer blokuje ten host, START może ponownie uruchomić wyłącznie bezczynną usługę. Nie stosujemy wildcardów, publicznych tuneli ani wyłączania weryfikacji Origin. Jeżeli Colab lub przeglądarka nie udostępnią prawidłowej domeny, korzystaj z notebookowego formularza AIO.

**Odświeżanie proxy V3:** po dłuższej rozgrzewce lub nieudanym lokalnym teście Host/API/HTML notebook pobiera aktualny URL przez oficjalne Colab proxyPort. Jeśli nowy host wymaga zmiany, ponownie uruchamia wyłącznie bezczynną usługę i sprawdza odpowiedź, zachowując istniejące modele. Jeśli trwa generowanie, nie przerywa utworu. Lokalny test HTTP nie jest potwierdzeniem działania przeglądarki.

[Notebook One Click – zgodność wsteczna](https://colab.research.google.com/github/FuzzsT/ACE/blob/main/ACE_Music_OneClick.ipynb). Zalecana ścieżka pozostaje V4.

**V4 Private Gateway:** Colab może przekazać inny Host niż adres widoczny w przeglądarce. Domyślna prywatna bramka wiąże tylko 127.0.0.1, pobiera losowy port z systemu, uzyskuje jego adres z Colab i potwierdza faktyczny Host przy pierwszym otwarciu linku z nieprzewidywalnym identyfikatorem. Do ACE przesyła wyłącznie żądania loopback, zachowując kontrolę pochodzenia dla POST i nie przekazując ciasteczek/tokenów Colab. Bez publicznych tuneli i bez restartu modeli. Nie publikuj adresu sesji. [V3 – zgodność wsteczna](https://colab.research.google.com/github/FuzzsT/ACE/blob/main/ACE_Music_OneClick_V3.ipynb).

### V4.1 – odporność na błędy Google Drive

Gdy wystąpi `ValueError: mount failed`, domyślne `DRIVE_MODE=auto` kontynuuje na SSD Colab. `local` pomija montowanie całkowicie, `required` wymaga udanego montowania i zapisu. `DRIVE_TIMEOUT_SECONDS=45` ogranicza próbę montowania (autoryzacja może potrwać dłużej). Sprawdzamy rzeczywisty mount i możliwość zapisu dla każdego katalogu. Nie kasujemy plików z Dysku. Aktywna usługa najpierw pokaże panel, a potem spróbuje zapisać istniejące modele. Pliki lokalne znikają po usunięciu runtime; kolejne START w tej samej sesji mogą je wykorzystać. `launch-report.json` zawiera sekcję `storage` oraz znacznik `gateway_ready`. [Problemy z Drive w FAQ Colab](https://research.google.com/colaboratory/faq.html#drive-timeout).

### V4.2 – credential propagation

Błąd `MessageError: Error: credential propagation was unsuccessful` jest błędem autoryzacji frontendu Colab, a nie GPU. W `DRIVE_MODE=auto` wszystkie zwykłe wyjątki opcjonalnego montowania i dostępu do katalogów przechodzą na SSD; ręczne przerwanie nadal przerywa start. Kolejne START w tej samej sesji pomijają znaną nieudaną autoryzację, chyba że ustawisz `RETRY_DRIVE_AUTH=True` lub ręcznie zamontujesz Drive. `local` nadal całkowicie pomija próbę. `required` sygnalizuje brak trwałego magazynu. [Implementacja MessageError](https://github.com/googlecolab/colabtools/blob/main/google/colab/_message.py).

### V4.3 – stabilność generowania i Studio

- Od V4.8 domyślny `fast-auto` wybiera na T4 z ≥13 GiB wolnego VRAM GPU-first staged bez wymuszonych kopii pinned DiT i dekodera; starszy `safe-int4` pozostaje opcją awaryjną z niskim VRAM. Przy większym GPU nadal korzysta z szybkich profili. Ręczny `stream-int4` pozostaje dostępny po udanym teście. To ograniczenie ryzyka, nie potwierdzona diagnoza crashu. `model worker exited: None` oznacza EOF bez ustalonego jeszcze kodu zakończenia procesu.
- Przy awarii w działającej sesji zaznacz `RESTART_SAFE_PROFILE=True` i uruchom START, tylko gdy usługa jest bezczynna. Nie kasuje modeli ani automatycznie nie ponawia utworu. Następnie odznacz, aby dalej używać szybkiego wznowienia. Przy braku miejsca w /dev/shm low-VRAM używa upstreamowego IPC fused zamiast SHM.
- Domyślnie instalacja i rejestracja SheetSage2 odbywa się przed pokazaniem Studio. Można włączyć `GENERATOR_FIRST=True` dla wcześniejszego panelu; wtedy istniejące okno instalacji należy zamknąć/odświeżyć po komunikacie o gotowości. Dodatki pozostają opcjonalne.
- Domyślnie jedna osobna karta Studio, bez równoległego iframe. Visuals: wybierz ukończony lub zatrzymany utwór z listy albo przeciągnij jego kartę wewnątrz tego samego Studio. Dla oficjalnego v0.4.2 prywatna bramka stosuje dwie wąskie poprawki JS tylko gdy odpowiedź jest identyczna bajtowo z odpowiednim plikiem z repozytorium upstream: stabilna lista utworów, walidowane przeciąganie wewnętrzne, czytelny status generacji ze świeżością odczytu. Inne wydania i inne pliki są nietknięte. `PATCH_STUDIO_UI=False` wyłącza poprawki. Raport `proxy.studio_visuals_patched` / `studio_status_patched` potwierdza faktyczne zastosowanie w przeglądarce, nie test wizualny.
- W tej samej sesji uruchom `ace_diagnostics(show_logs=True)` w nowej komórce po błędzie; pokaże końcówki audio/LM/service oraz pamięć RAM, GPU i SHM. Liczniki cgroup i sygnały w logach mogą być historyczne, nie dowodzą przyczyny. Przed wysłaniem logów usuń prywatne dane. [Worker v0.4.2](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.2/acemusic/process.py) · [profile audio i RAM](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.2/acemusic/backend/README.md).

### V4.4 – szybszy START i płynniejsze Studio

- Dla v0.4.2 `BATCH_MODEL_DOWNLOADS=True` uruchamia jeden oficjalny download z opcjonalnymi flagami zamiast wielokrotnie skanować te same duże wagi na Drive. Nie wyłącza weryfikacji. Jeśli wspólny etap nie przejdzie, podstawowy model i dodatki są sprawdzane oddzielnie. Instalacja Pythona SheetSage pozostaje lokalna. W trybie generator-first nie czeka na SheetSage.
- Pełny log jest nadal zapisywany. Notebook wyświetla co ok. 4 s rozpoznane linie postępu pobierania (zawsze błędy i komunikaty), a `VERBOSE_MODEL_PROGRESS=True` pokazuje wszystkie.
- Przy identycznym aktualnym oficjalnym adresie Colab, porcie i konfiguracji bramki kolejny START zachowuje działającą kartę Studio. Przy zmianie połączenia tworzy nową bramkę; stara nie jest zamykana przed uzyskaniem nowego adresu. Krótkie zapytania GET o stan kończą się błędem 504 po 20 s zamiast wisieć do 600 s; długie operacje pozostają bez zmian. Nie ponawiamy POST.
- Visuals nie czeka na odczyt katalogu modeli wideo, żeby zaoferować listę utworów; nowszy wybór wygrywa nad odpowiedzią starszego. Status ACE jest odczytywany dodatkowo tylko na widocznej stronie, gdy nie ma świeżego odczytu generowania, z oznaczeniem braku aktualnych danych.
- Identyczny lokalny cache kompilacji oraz niezmienione archiwum Drive nie są ponownie kopiowane w tej sesji; w razie zmian zapis trwa jak wcześniej. Znaczniki oparte na metadanych nie zastępują kontroli zgodności vLLM.

Nie podajemy obietnicy skrócenia faktycznej generacji bez benchmarku GPU. Profil T4 pozostaje stabilniejszym staged; tryb streaming nadal można wybrać ręcznie.

### V4.5 — two devices via the private Colab relay

`ALLOW_REMOTE=True` allows two **separate private Colab relay slots** (primary/secondary) in the same live Python kernel. It is not a public share URL. Select primary on the first device. On the second device, sign in with the same account and attach the notebook to the same already-running eligible Colab runtime; select secondary and START. A fresh private link is created (or reused for that slot), independent host bootstrap/Origin validation remains in place. If no ACE instance is present in that kernel, secondary START prints the issue and does not install or launch another GPU service. It never mounts Drive or restarts ACE. Each slot is reused only when the official relay URL matches; unsuccessful relay initialization leaves the old slot active. Switching to `ALLOW_REMOTE=False` with primary closes the second bridge. Colab's authentication, session, and plan limitations still apply. The private link alone does not grant access on another account/device; no public tunnels, no bypass. Colab browser access from two physical devices has not been live-tested.

## V4.6 — Live GPU, czas generowania i responsywność

- Pasek statusu: oddzielny ETA etapu i szacunek czasu pozostałego audio wyłącznie po mierzalnym postępie, aktualny odczyt GPU/RAM i ostrzeżenie o braku postępu. Stary `Free memory` w Runtime pozostaje pomiarem startowym.
- Lokalne MP3/WAV trafiają do Library, nie do pliku ustawień JSON. Cover nadal jest nową interpretacją.
- Ograniczony cache pierwszych 90 s ukończonego utworu i porcjowane renderowanie PCM; cache jest tylko w pamięci karty, nie na Dysku.
- `HOT_MODEL_COPY=True` opcjonalnie przenosi zweryfikowane wagi na szybszy dysk bieżącego runtime; pierwsza kopia kosztuje czas i wymaga miejsca. Link Studio jest pokazywany przed zapisem archiwum kompilacji.
- [Extended bez AI — własne nagranie i ręcznie wskazany fragment](https://colab.research.google.com/github/FuzzsT/ACE/blob/main/ACE_Audio_Extend.ipynb) to niezależna edycja CPU, bez zmiany gatunku i tempa.

## V4.7 — szybki odsłuch zaimportowanego audio

Import jest przechowywany przez ACE jako stereo PCM 48 kHz; oryginalny MP3 nie jest przechowywany. Wcześniejszy odtwarzacz prosił worker o znormalizowane porcje PCM, co mogło długo trwać. Nowa funkcja strumieniuje istniejące próbki w prywatnej bramce bez ponownego renderowania; pełny modelowy edytor pozostaje dostępny. Rozszerzenie WAV powtarza wyłącznie ręcznie wskazany fragment dostarczonego audio. Nie jest coverem ani generacją. Uprawnienia i ochrona Host pozostają bez zmian. [Porównanie plików i osobny edytor](https://colab.research.google.com/github/FuzzsT/ACE/blob/main/ACE_Audio_Extend.ipynb).

## V4.8 — GPU-first INT4

Na podstawie kodu upstream v0.4.2: `LOW_VRAM=1` ogranicza audio do 4 GiB i wymusza `take_turns()`, który tworzy przypięte kopie DiT/dekodera w RAM niezależnie od limitu pinned RAM. Nowy `gpu-first-int4` (SM75+, ≥13 GiB wolnego VRAM) utrzymuje DiT i dekoder na GPU podczas etapu audio (`LOW_VRAM=0`), parkuje jedynie enkodery tekstowe w mapowanych plikach (`PARK_ENCODERS=1`, `PIN_ENCODERS=0`), zachowuje staged LM/INT4 i FP16 na T4. `fast-auto` wybiera go na odpowiednich kartach, bez sztucznego rezerwowania VRAM. `RESTART_SELECTED_PROFILE=True` aktualizuje tylko bezczynną usługę. Gdy wersja upstream nie jest zweryfikowana albo start wykryje rzeczywisty błąd pamięci, wraca do `safe-int4`. W Studio widać rzeczywiste próbki obciążenia GPU, szczyt VRAM i rozróżnienie anonimowej RAM od cache plików. Efekt wydajności wymaga pomiaru na żywo, nie jest gwarantowany.

## V4.9 — Visuals: muzyczne akcenty i różnorodność scen
Piłka ląduje na silniejszych lokalnych atakach zmierzonego audio (także pomiędzy uderzeniami siatki), a nuty wyznaczają jej pozycję. W przerwach korzysta z siatki tempa; błysk shaderów uwzględnia rzeczywiste transjenty. Domyślne nowe filmy mieszają sześć istniejących scen, cięcia automatyczne i zmiany ujęcia są dopasowywane do akcentów przy taktach. Ręczne cięcia i zapisane edycje pozostają nienaruszone. Dotyczy tylko prywatnej bramki i zgodnych zasobów upstream v0.4.2, przy `PATCH_STUDIO_UI=True`. To nie generuje muzyki ani nowych modeli wideo.
