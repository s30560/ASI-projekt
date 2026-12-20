# docker/ — obrazy kontenerów

> Scaffold do rozwijania w Sprintach 4 i 5. Dockerfile i Compose piszą zespoły.

| Plik | Sprint | Kontrakt |
|---|---|---|
| `docker/api.Dockerfile` | S4 | obraz API bez condy; wersje bibliotek modelu jak w treningu; port z `$PORT`; bez sekretów i adresów w obrazie |
| `.dockerignore` (katalog główny) | S4 | do obrazu nie trafiają dane, sekrety ani lokalne artefakty |
| `.env.example` (katalog główny) | S4, uzupełniany w S5 | nazwy zmiennych bez prawdziwych wartości |
| `docker/ui.Dockerfile` | S5 | obraz UI bez zależności ML |
| `docker-compose.yml` (katalog główny) | S5 | usługi `api`, `ui` i `db` (Postgres z nazwanym wolumenem), konfiguracja z `.env`, healthchecki |

Na potrzeby Cloud Run obraz API budujemy jako `linux/amd64` (pre-flight w S5, wdrożenie w S6).

## Sprint 4 — lokalna weryfikacja kontenera API

Po przygotowaniu `docker/api.Dockerfile` można zbudować obraz poleceniem:

```bash
docker build -f docker/api.Dockerfile -t asi-api:s4 .
```

Następnie zespół uruchamia kontener z `PORT`, konfiguracją `API_KEY`, trybem `sql`
i **wolumenem na bazę SQLite**. Ścieżka wolumenu i zmienna `DATABASE_URL` muszą
odpowiadać zaimplementowanej konfiguracji. Do obrazu nie kopiujcie `.env`,
sekretów, pełnych danych ani lokalnych artefaktów nieprzeznaczonych do wdrożenia.

Sprawdźcie wspólnym smoke testem `/healthz`, `/predict`, zapis rekordu i brak
publicznego dostępu do `/predict` bez tokenu. Powtórzcie uruchomienie z limitem
`docker run --memory ...`. Konkretny limit dobierzcie do waszego modelu i zanotujcie
wynik. **Pełny trening i pobieranie W&B nie są częścią smoke testu API.**

Obraz musi umieć wczytać wybrany model ze Sprintu 3, dlatego wersje bibliotek
modelowych muszą być zgodne z pakietem modelu; sam `preflight-s4.txt` nie wystarczy.

### SQLite na wolumenie (tryb `sql`)

Plik bazy **nie jest częścią obrazu**. Obraz zawiera tylko pusty katalog
`/app/data/db` (właściciel: użytkownik `app`), a baza jest tworzona przez SQLAlchemy
przy starcie w tym katalogu. Katalog montujemy z hosta, więc usunięcie kontenera nie
usuwa predykcji.

| Gdzie | Ścieżka |
|---|---|
| host | `data/db/` (ignorowane przez `.gitignore`, wykluczone przez `.dockerignore`) |
| kontener | `/app/data/db/` |
| `DATABASE_URL` | `sqlite:///data/db/predictions.db` (ścieżka względna do `WORKDIR /app`) |

Lokalny `.env` tworzymy z `.env.example` i wpisujemy własny `API_KEY`
(`.env` nigdy nie trafia do repozytorium ani do obrazu).

```powershell
# PowerShell (Windows)
New-Item -ItemType Directory -Force data/db
docker run -d --name asi-api -p 8080:8080 --env-file .env `
  -v "${PWD}/data/db:/app/data/db" asi-api:s4
```

```bash
# bash (Linux/macOS)
mkdir -p data/db
docker run -d --name asi-api -p 8080:8080 --env-file .env \
  -v "$(pwd)/data/db:/app/data/db" asi-api:s4
```

Smoke test (czyta `API_KEY` ze zmiennej środowiskowej albo z `--api-key`):

```bash
python scripts/smoke_test_api.py --base-url http://127.0.0.1:8080 \
  --api-key <API_KEY z .env> --sqlite-path data/db/predictions.db
```

Sprawdzenie trwałości: `docker rm -f asi-api`, ponowne `docker run` z tym samym `-v`
i ponowny smoke test. Liczba rekordów w `predictions` rośnie zamiast zaczynać się od 1.

### Wyniki weryfikacji (20.12.2026, Docker 29.9.3, Windows 11)

| Sprawdzenie | Wynik |
|---|---|
| Rozmiar obrazu `asi-api:s4` | 1.21 GB |
| Smoke test w trybie `sql` (healthz, 401 bez tokenu / zły token, 422, predict, zapis) | przeszedł, 1 rekord |
| Kontener usunięty i uruchomiony ponownie z tym samym wolumenem | przeszedł, 2 rekordy (baza przetrwała) |
| `--memory=512m`, start do `/healthz` | ok, ~2.1 s, po predykcji ~172 MiB, bez OOM |
| `--memory=256m`, start do `/healthz` | ok, ~2.0 s, po predykcji ~172 MiB, bez OOM |

Wniosek dla Cloud Run: 512 MiB daje zapas ponad 2× względem zmierzonego zużycia.
