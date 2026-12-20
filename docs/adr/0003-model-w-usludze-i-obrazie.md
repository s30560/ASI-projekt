# ADR-3: Jak model trafia do usługi i obrazu, stan i konfiguracja systemu

- **Status:** proponowany (szkic S4; uzupełnienie w S5, finalizacja w S6)
- **Sprint:** S4
- **Autor:** Tadeusz Kucza-Kuczyński
- **Recenzent:** Damian Pisański

> ADR-3 rozwijamy przez trzy sprinty. Ta wersja (S4) odpowiada tylko na pytanie:
> **jak model trafia do usługi i obrazu?** Stan i konfiguracja w systemie wielousługowym
> (S5) oraz sekrety, cloud persistence i deployment (S6) zostaną dopisane później.

## Kontekst

W Sprincie 3 (ADR-2) wybraliśmy model produkcyjny: AutoGluon `TabularPredictor`,
zapisany jako pakiet `data/06_models/package/` (`metadata.json` + katalog `model/`)
i oznaczony w W&B aliasem `production`. W Sprincie 4 model obsługuje pojedyncze rekordy
w FastAPI uruchamianym w kontenerze, a w Sprincie 6 ten sam obraz trafi do Cloud Run.

Ograniczenia:

- model ma być ładowany **raz** przy starcie usługi, a nie przy każdym requestcie;
- wersje bibliotek w obrazie muszą zgadzać się z tymi z treningu (AutoGluon, LightGBM,
  CatBoost), inaczej pakiet się nie wczyta;
- w obrazie nie ma sekretów (`API_KEY`, klucz W&B) ani danych;
- smoke test API nie może zależeć od treningu ani od pobierania z W&B;
- Cloud Run skaluje do zera, więc liczy się czas zimnego startu i pamięć instancji.

## Rozważone opcje

1. **A: pakiet modelu kopiowany do obrazu w czasie budowania.**
   `COPY data/06_models/package/` w `docker/api.Dockerfile`; usługa czyta go z
   `MODEL_PACKAGE_DIR` przez `load_model_package` (tę samą funkcję co smoke test S3).
2. **B: pobieranie artefaktu z W&B (alias `production`) przy starcie kontenera.**
   Obraz zawiera tylko kod, a model jest ściągany w `lifespan`.
3. **C: model montowany z wolumenu w czasie uruchomienia.**
   Obraz bez modelu, katalog pakietu podłączany przez `-v` (lokalnie) lub volume w chmurze.

## Decyzja

Wybieramy **opcję A**: pakiet modelu jest częścią obrazu API.

- `docker/api.Dockerfile` kopiuje `data/06_models/package/`; `.dockerignore` przepuszcza
  wyłącznie ten katalog z `data/`, więc dane i lokalne artefakty nie trafiają do obrazu.
- Biblioteki instalujemy z `requirements/api.txt` z `constraints.txt`, czyli tymi samymi
  przypiętymi wersjami co w treningu.
- Model ładujemy raz w `lifespan` (`src/asi_project/api/app.py`) przez
  `load_model_package` i trzymamy w `app.state`. `/healthz` zwraca `model_version`
  z metadanych pakietu (np. `TabularPredictor-5fd421b`), więc wiadomo, który model
  jest w danym obrazie.
- Jeden tag obrazu oznacza jedną wersję modelu. Zmiana modelu = nowy build obrazu.
- Konfiguracja i sekrety nie są w obrazie: `API_KEY`, `PERSISTENCE_MODE`, `DATABASE_URL`
  podajemy przy `docker run` (`--env-file .env`). Plik SQLite leży na wolumenie
  `data/db` → `/app/data/db`, poza obrazem (szczegóły i polecenia: `docker/README.md`).

| Wielkość | Wartość | Skąd pochodzi |
|---|---|---|
| Rozmiar pakietu modelu | ~0.9 MB | `du -sh data/06_models/package` |
| Rozmiar obrazu API | 1.21 GB | `docker images asi-api:s4` |
| Start kontenera do `/healthz` = 200 (z wczytaniem modelu) | ~2.0-2.1 s | pomiar lokalny 20.12.2026 |
| Pamięć kontenera po predykcji | ~172 MiB | `docker stats`, działa przy `--memory=256m` i `512m` |
| Pamięć po wczytaniu modelu (sam model) | 96.38 MB | ADR-2, W&B `load_memory_mb` |

Pakiet stanowi ułamek procenta obrazu (~0.9 MB z 1.21 GB; resztę zajmują Python
i biblioteki ML), więc wbudowanie modelu praktycznie nie zwiększa obrazu ani czasu
budowania, a usuwa zależność od sieci przy starcie.

## Odrzucone alternatywy

- **B (W&B przy starcie)**: usługa potrzebowałaby klucza W&B w runtime (kolejny sekret
  w Cloud Run) i dostępu do sieci przy każdym zimnym starcie. Awaria lub limit W&B
  blokowałby start usługi, a smoke test zależałby od zewnętrznego serwisu. Ten sam tag
  obrazu mógłby też dać inny model, gdyby alias `production` przesunięto na inną wersję,
  więc obraz przestaje być odtwarzalny.
- **C (wolumen z modelem)**: wersja modelu nie jest związana z obrazem, przez co łatwo
  uruchomić kod z niezgodnym pakietem. Cloud Run nie daje prostego, trwałego wolumenu
  lokalnego, więc i tak trzeba by sięgnąć po zewnętrzny storage (wraca problem z opcji B).

## Konsekwencje

- **Łatwiej:** obraz jest samowystarczalny i odtwarzalny (tag → model), start nie
  zależy od sieci ani sekretów W&B, a smoke test działa offline.
- **Trudniej:** każda zmiana modelu wymaga przebudowania i ponownego wypchnięcia obrazu.
  Pakiet musi być dostępny w kontekście budowania (lokalnie lub w CI).
- **Do zrobienia:**
  - S5: stan i konfiguracja w Docker Compose (API + UI + Postgres na nazwanym wolumenie),
    ten sam kontrakt persistence co dla SQLite;
  - S6: obraz `linux/amd64` w Artifact Registry, `API_KEY` z Secret Manager, decyzja
    o persistence w Cloud Run (domyślnie `disabled`), pamięć instancji na podstawie
    pomiaru `--memory` (512 MiB daje >2x zapasu).

## Historia

| Data | Zmiana |
|---|---|
| 20.12.2026 | utworzenie szkicu S4: jak model trafia do usługi i obrazu |
