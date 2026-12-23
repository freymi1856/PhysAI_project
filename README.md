# PandaPickCube · Physical AI, спринт 3

Практика № 2. Сравнение пяти конфигураций обучения робота Franka Panda в MuJoCo. Политика PPO учится поднимать куб и переносить его к заданной цели.

[![Открыть в Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/freymi1856/PhysAI_project/blob/main/train.ipynb)

1. В Colab выберите среду выполнения **T4 GPU** и нажмите **Выполнить все**.
2. Подтвердите подключение Google Диска. TensorBoard и чекпоинты сохраняются во время обучения в `Мой диск/PhysicalAI/Practice2/practice2`.
3. Скачайте `physicalai-results.zip` из последней ячейки либо из этой папки на Диске. В архиве папка `results/` с таблицей, графиками и эпизодами инференса. Конфигурации и результаты можно проверить по файлам JSON.

Методика, настройки и гипотезы описаны в [отчёте](report.md). Базовый цикл PPO и критерий SR взяты из [репозитория Практики 1](https://git.sourcecraft.dev/practicum/ap-physicalai-1).

## Сдача преподавателю

После публикации результатов создай [Яндекс Документ](https://docs.yandex.ru/) с названием «Фамилия Имя, вуз». Укажи в нём ФИО, учебную почту и ссылку на [публичный GitHub-репозиторий](https://github.com/freymi1856/PhysAI_project). Включи редактирование по ссылке. В [форме сдачи](https://forms.yandex.ru/surveys/13886455.221832428862616f9d93e931bf8ed4c32b05829c) выбери вуз и преподавателя, вставь ссылку на Яндекс Документ.
