# Talking Avatar

Backend сервис, который из текста генерирует короткое видео: аватар произносит этот текст с синхронизацией губ, мимикой и движением головы.

## Демо

![demo](examples/sample.gif)

Полное видео с аудио: [examples/sample.mp4](examples/sample.mp4).

## Что было сделано

1. Admin панель для лёгкой демонстрации работы.
2. Swagger для тестирования API запросов из ТЗ.
3. Синтез речи TTS из ТЗ с помощью Coqui XTTS v2.
4. LipSync из ТЗ с помощью SadTalker, он же добавляет мимику и движение головы персонажу.
   - 4.1. GFPGAN добавляет лицу детализации.
   - 4.2. ffmpeg работает с форматами + добавляет небольшую тишину в начале и в конце, чтобы аватар плавно входил в речь, а не выстреливал.
   - 4.3. Движение зрачком с помощью mediapipe FaceMesh + OpenCV: первый определяет положение зрачка, второй смещает его в пределах нескольких пикселей.
5. Поддержка фоновой обработки и системы очередей с возвратом ссылок, чтобы не блокировать API во время генерации: Celery + Redis.
6. Защита от повторной генерации одинакового запроса (дедупликация по SHA-256 хешу всех входов, включая выбранный движок и настройки).
7. Валидация входного текста и ограничение длины видео до 600 символов, чтобы не ждать долгой генерации.
8. Возможность выбрать своего аватара (загрузка изображения) или загрузить семпл голоса для клонирования через XTTS.
9. Структурированное логирование с проброской `job_id` через все стадии пайплайна; статус и stage пишутся на job hash в Redis, видны через `GET /jobs/{id}` и `docker compose logs -f worker`.
10. Docker контейнеры, примеры API запросов (input/output) и вся документация в репозитории.

## Стек

Активные библиотеки на продакшен-пути:

| Слой | Библиотека | Что делает |
|---|---|---|
| TTS | Coqui XTTS v2 | Синтез речи из текста, поддержка клонирования голоса из короткого семпла |
| Lip-sync + анимация головы | SadTalker | Из одного фото генерирует видео: говорящая голова с мимикой и движением головы под аудио |
| Face restoration | GFPGAN | Восстанавливает детализацию лица после SadTalker, отдаёт sharpness обратно |
| Iris detection | mediapipe FaceMesh | Определяет положение зрачка на каждом кадре (refine_landmarks для iris ландмарок) |
| Frame I/O + warp | OpenCV | Читает/пишет кадры, делает микро-сдвиг зрачка через cv2.warpAffine |
| Audio/video mux | ffmpeg | Добавляет тишину в TTS аудио, мукс кадров с аудио в финальный mp4 |
| Face detect (transitive) | facexlib | Внутри SadTalker и GFPGAN: детект лица и 98-pt ландмарок |
| API | FastAPI | REST API, автогенерация Swagger |
| Очередь | Celery (solo pool) | Фоновая обработка задач без блокировки API |
| Брокер + cache | Redis | Очередь задач, дедуп по хешу, статусы |

## Установка на чистую Ubuntu 24.04

Все команды выполняются под обычным пользователем; `sudo` запрашивается там, где он нужен.

### Шаг 1. Базовые зависимости

На стоковой Ubuntu 24.04 `apt upgrade` запустит интерактивный `needrestart`, поэтому отключаем его и `DEBIAN_FRONTEND` сразу:

```bash
sudo DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a apt update
sudo DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a apt upgrade -y
sudo apt install -y curl ca-certificates gnupg lsb-release git ubuntu-drivers-common linux-headers-$(uname -r)
```

### Шаг 2. NVIDIA драйвер

Для работы SadTalker, XTTS и GFPGAN нужна NVIDIA видеокарта. Установить рекомендованный драйвер:

```bash
sudo ubuntu-drivers install
sudo reboot
```

После перезагрузки проверьте, что драйвер видит карту:

```bash
nvidia-smi
```

### Шаг 3. Docker Engine + Compose plugin

Официальный репозиторий Docker:

```bash
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu $(lsb_release -cs) stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```

Добавьте пользователя в группу docker, чтобы не нужен был sudo:

```bash
sudo usermod -aG docker $USER
newgrp docker
docker compose version
```

### Шаг 4. NVIDIA Container Toolkit

Чтобы Docker контейнеры могли использовать GPU:

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt update
sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Проверка, что GPU доступна из контейнера:

```bash
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
```

Если используется rootless Docker, сгенерируйте CDI:

```bash
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
```

### Шаг 5. Клон репозитория

```bash
git clone https://github.com/Wodjess/Talking_Avatar.git
cd Talking_Avatar
```

### Шаг 6. Конфигурация

```bash
cp .env.example .env
mkdir -p ui-dist
```

Каталог `ui-dist` должен существовать заранее, потому что `docker-compose.yml` биндит его в API контейнер. Пока он пуст, ручка `/ui/` будет отдавать 404, но Swagger и API работают независимо. Содержимое появляется на Шаге 10.

Минимально для качественного результата откройте `.env` и установите:

```
REALISM_PRESET=max
GAZE_PASS=on
SADTALKER_REF_EYEBLINK=/app/assets/blink_ref.mp4
SADTALKER_PREPROCESS=extfull
```

`REALISM_PRESET=max` включает XTTS v2 + SadTalker + GFPGAN сразу. `GAZE_PASS=on` добавляет движение зрачков. Остальные значения по умолчанию работают сразу.

### Шаг 7. Сборка образа

```bash
docker compose build
```

Первая сборка собирает несколько изолированных venv (XTTS, SadTalker, gaze) внутри образа. Это занимает 15-30 минут на чистой машине.

### Шаг 8. Запуск

```bash
docker compose up -d
```

При первом запуске воркер скачает веса моделей в named volumes:

* SadTalker: около 1 ГБ
* XTTS v2: около 1.8 ГБ
* GFPGAN: около 333 МБ

Это разовая операция, при последующих стартах ничего не качается.

Проверьте статус и логи:

```bash
docker compose ps
docker compose logs -f worker
```

Когда в логах воркера появится строка `celery worker ready`, сервис готов принимать задачи.

### Шаг 9. Доступ

* Swagger: http://localhost:8000/docs
* Health: http://localhost:8000/health
* Admin панель (SPA): http://localhost:8000/ui/ (если собран фронтенд, см. раздел ниже)

### Шаг 10. Сборка фронтенда (опционально)

Admin панель собирается отдельно. Нужен Node.js 20+:

```bash
sudo apt install -y nodejs npm
cd frontend
npm install
npm run build
cd ..
rm -rf ui-dist
cp -r frontend/dist ui-dist
docker compose restart api
```

Каталог `./ui-dist` биндится в API контейнер по пути `/app/static/ui` (см. `docker-compose.yml`), поэтому никакой пересборки образа не нужно. После рестарта `http://localhost:8000/ui/` отдаёт собранный SPA.

## API примеры

### Создание задачи

```bash
curl -X POST http://localhost:8000/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Привет! Это тест.",
    "language": "ru",
    "voice": "Claribel Dervla",
    "avatar_id": "default.png"
  }'
```

Ответ:

```json
{
  "job_id": "a1b2c3d4e5f6",
  "status": "queued",
  "cached": false,
  "status_url": "http://localhost:8000/jobs/a1b2c3d4e5f6"
}
```

### Опрос статуса

```bash
curl http://localhost:8000/jobs/a1b2c3d4e5f6
```

Пока обрабатывается:

```json
{
  "job_id": "a1b2c3d4e5f6",
  "status": "processing",
  "stage": "lip_sync",
  "progress": 50,
  "result_url": null
}
```

Когда готово:

```json
{
  "job_id": "a1b2c3d4e5f6",
  "status": "done",
  "stage": "done",
  "progress": 100,
  "duration_sec": 4.8,
  "result_url": "http://localhost:8000/jobs/a1b2c3d4e5f6/video",
  "poster_url": "http://localhost:8000/jobs/a1b2c3d4e5f6/poster"
}
```

### Скачивание видео

```bash
curl -o result.mp4 http://localhost:8000/jobs/a1b2c3d4e5f6/video
```

### Загрузка своего аватара

```bash
curl -X POST http://localhost:8000/avatars \
  -F "file=@my_photo.jpg"
```

Ответ содержит `avatar_id`, который передавайте в `POST /jobs`.

### Удаление аватара

```bash
curl -X DELETE http://localhost:8000/avatars/{avatar_id}
```

Возвращает 204 при успехе, 422 для встроенных аватаров (они защищены).

### Список голосов

```bash
curl http://localhost:8000/voices
```

### Список аватаров

```bash
curl http://localhost:8000/avatars
```

### Клонирование голоса (только для XTTS)

```bash
curl -X POST http://localhost:8000/voice-samples \
  -F "file=@my_voice.wav"
```

Передайте возвращённый `voice_sample` в `POST /jobs`.

### Per-job настройки (опционально)

В `POST /jobs` можно добавить:

* `expression_scale` (0.5 до 2.5): интенсивность мимики
* `idle_padding_sec` (0 до 3): тишина в начале и в конце
* `still_mode` (bool): уменьшить движение головы
* `gaze_pass` ("off" или "on"): включить движение зрачков для этой задачи

## Конфигурация

Основные переменные в `.env`:

| Переменная | Описание | По умолчанию |
|---|---|---|
| `REALISM_PRESET` | `max` включает XTTS v2 + SadTalker + GFPGAN, пусто = выбор движков вручную | пусто |
| `TTS_ENGINE` | Движок синтеза речи (`xtts` для качества и клонирования) | задаётся через PRESET |
| `LIPSYNC_ENGINE` | Движок lip-sync (`sadtalker` для полной анимации головы) | задаётся через PRESET |
| `UPSCALE` | `gfpgan` для face restore, `off` чтобы выключить | задаётся через PRESET |
| `SADTALKER_EXPRESSION_SCALE` | Интенсивность мимики, диапазон (0, 3.0] | 1.3 |
| `SADTALKER_PREPROCESS` | `extfull` рекомендуется (extended crop, лучшее склеивание) | full |
| `SADTALKER_REF_EYEBLINK` | Путь к референс-видео для детерминированного ритма моргания | пусто |
| `IDLE_PADDING_SEC` | Секунд тишины в начале и в конце | 0.4 |
| `GAZE_PASS` | `on` для движения зрачков, `off` чтобы выключить | off |
| `MAX_TEXT_LENGTH` | Лимит длины текста в символах | 600 |
| `MAX_AUDIO_SECONDS` | Жёсткий cap на длину итогового видео | 60 |
| `RESULT_TTL_SECONDS` | Сколько хранится готовая задача | 86400 (24ч) |
| `VIDEO_FPS` | Кадры в секунду | 25 |

Полный список в `.env.example` с комментариями.

## Ограничения и допущения

1. Нужна NVIDIA GPU. SadTalker, XTTS и GFPGAN на CPU работают, но крайне медленно (минуты на клип). Тестировалось на современных Blackwell-картах (sm_120, CUDA 12.8); на более старых GPU образ должен собираться, но возможно потребуются подкручивания версий PyTorch.
2. XTTS v2 распространяется под Coqui Public Model License (CPML). Лицензия запрещает коммерческое использование; для прод-сценариев нужна отдельная лицензия от Coqui.
3. На демо нет аутентификации. API открыт; для production добавьте reverse proxy с auth.
4. Первая сборка образа долгая (15-30 минут): несколько изолированных venv + клонирование вендорных репозиториев.
5. Первый запуск с пустыми volume долгий: воркер скачивает около 3 ГБ весов моделей перед обработкой первой задачи.
6. Лимит текста 600 символов и видео 60 секунд держится осознанно: длиннее, XTTS начинает деградировать, а ожидание становится неприемлемым для демо.
7. Готовые задачи хранятся 24 часа, потом GC чистит файлы и Redis. Длительное хранение нужно настраивать отдельно.
8. Concurrency воркера = 1 (Celery solo pool). Параллельные запросы стоят в очереди; CUDA не выживает prefork.
9. Аватары и аудио, загруженные через API, хранятся локально в data volume; soft-delete переносит их в `data/uploads/.trash/`, оттуда их подметает периодический cleanup через 30 дней.

## Структура репозитория

```
app/                 Backend (FastAPI + Celery + pipeline)
frontend/            React + Vite SPA для admin панели
scripts/             Subprocess launchers для venv-изолированных движков
docker/              Entrypoints для воркера
patches/             Подключаемые патчи для вендорных репозиториев
tests/               140 backend тестов (pytest)
assets/              Стартовые аватары
examples/            sample.mp4 и пара демо-роликов
Dockerfile           Сборка единого образа для api и worker
docker-compose.yml   redis + api + worker
.env.example         Шаблон конфигурации с комментариями
```

## Тесты

Внутри контейнера:

```bash
docker compose exec api pytest -q
```

Локально (нужен Python 3.10 и зависимости):

```bash
pip install -r requirements.txt
pytest -q
```

Текущий статус: 140 passed, 5 skipped.
