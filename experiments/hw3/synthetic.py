"""Seeded synthetic_v3 training examples from the published Guard experiment."""

import random
import re
from collections import Counter

from .synthetic_negatives import NEGATIVE_PATTERNS

LABELS = [
    "ADDRESS",
    "BIRTH_CERTIFICATE",
    "CREDIT_CARD",
    "CVC",
    "DRIVER_LICENSE",
    "EMAIL",
    "INN",
    "IP_ADDRESS",
    "KPP",
    "MILITARY_ID",
    "OGRN",
    "OGRNIP",
    "OMS",
    "PASSPORT",
    "PERSON",
    "PHONE",
    "SNILS",
    "TOKEN",
    "URL",
]
REVISION = "synthetic_v3_authored_1"

FRAMES = {
    "ADDRESS": [
        "В карточке доставки оставили адрес: {v}.",
        "В письме адрес для документов записан так: {v}.",
        "Для обратной связи указан адрес проживания: {v}.",
        "В заявлении место регистрации: {v}.",
        "Курьер подтвердил адрес назначения: {v}.",
        "В профиле получателя страна и город указаны так: {v}.",
        "Адрес посылки записан так: {v}; подъезд уточнят позже.",
        "В заметке к договору указан адрес {v}.",
        "В строке адреса нового сотрудника записано: {v}.",
        "В форме контактный адрес заполнен значением «{v}».",
    ],
    "BIRTH_CERTIFICATE": [
        "В архивной описи свидетельство о рождении значится под номером {v}.",
        "Для сверки записи акта рождения запросили {v}.",
        "Копию свидетельства серии {v} приложили к делу.",
        "В семейной папке нашли документ о рождении: {v}.",
        "Секретарь переписал номер свидетельства — {v}.",
        "В графе документа о рождении указано {v}.",
        "Архивариус выдал справку по свидетельству {v}.",
        "В запросе в ЗАГС сослались на серию и номер {v}.",
        "Скан свидетельства с реквизитом {v} получен.",
        "При восстановлении записи понадобился номер {v}.",
    ],
    "CREDIT_CARD": [
        "Оплату провели картой {v}.",
        "В чеке последние реквизиты карты записаны полностью: {v}.",
        "Кассир сверил номер карты {v}.",
        "Покупатель ввёл данные карты {v}.",
        "В выписке платёжная карта указана как {v}.",
        "Терминал принял карту с номером {v}.",
        "К оплате приложили карту {v}.",
        "В заявке на возврат указан номер карты {v}.",
        "Платёж прошёл по карте {v}.",
        "Бухгалтер сверила номер банковской карты — {v}.",
    ],
    "CVC": [
        "На обороте карты напечатан код {v}.",
        "При оплате запросили CVC {v}.",
        "Покупатель сообщил код безопасности карты: {v}.",
        "В платёжной форме ввели CVC/CVV {v}.",
        "Кассир попросил три цифры с оборота — {v}.",
        "Код проверки карты оказался {v}.",
        "Для подтверждения операции понадобился CVC {v}.",
        "Код безопасности для операции: {v}.",
        "Код безопасности для операции: {v}.",
        "Оператор сверил защитный код {v}.",
    ],
    "DRIVER_LICENSE": [
        "Водительское удостоверение выдано под номером {v}.",
        "Инспектор записал серию и номер прав: {v}.",
        "В заявлении реквизиты удостоверения водителя — {v}.",
        "Скан водительской карточки с номером {v} приложен.",
        "В поле водительского удостоверения указано {v}.",
        "Прокатчик сверил права {v}.",
        "В архиве автошколы нашли удостоверение {v}.",
        "Номер водительских прав: {v}.",
        "Копия документа водителя серии {v} поступила.",
        "При оформлении поездки проверили ВУ {v}.",
    ],
    "EMAIL": [
        "Ответ отправили на почту {v}.",
        "В подписи письма оставлен адрес {v}.",
        "Для квитанции указали электронную почту {v}.",
        "Организатор разослал материалы на {v}.",
        "В контактах редакции записан email {v}.",
        "Уведомление вернулось на адрес {v}.",
        "Попросили продублировать сообщение по адресу {v}.",
        "В заявке для связи указано {v}.",
        "Письмо от секретаря пришло с адреса {v}.",
        "В поле электронной почты стоит {v}.",
    ],
    "INN": [
        "В договор внесли ИНН {v}.",
        "Бухгалтер попросил указать номер налогоплательщика {v}.",
        "В счёте реквизит ИНН записан как {v}.",
        "Для проверки контрагента ввели ИНН {v}.",
        "В анкете налоговый номер — {v}.",
        "Карточка клиента содержит ИНН {v}.",
        "Заявление подписано, ИНН: {v}.",
        "В реквизитах организации указан налоговый номер {v}.",
        "Оператор сверил ИНН {v}.",
        "К платежу приложили данные с ИНН {v}.",
    ],
    "IP_ADDRESS": [
        "Журнал соединений показывает адрес узла {v}.",
        "Клиент подключился с IP {v}.",
        "В сетевой настройке шлюз задан как {v}.",
        "Администратор разрешил доступ с адреса {v}.",
        "Пакеты пришли от хоста {v}.",
        "В отчёте источник запроса — {v}.",
        "Для диагностики записали IP-адрес {v}.",
        "Маршрут ведёт к серверу {v}.",
        "В логе аутентификации указан адрес {v}.",
        "Узел мониторинга отвечает с {v}.",
    ],
    "KPP": [
        "В счёте КПП указан как {v}.",
        "Для договора запросили код постановки на учёт {v}.",
        "Бухгалтер сверил КПП организации {v}.",
        "В банковской карточке записали КПП {v}.",
        "Реквизит подразделения: КПП {v}.",
        "В форме контрагента поле КПП заполнено значением {v}.",
        "Платёжное поручение содержит КПП {v}.",
        "В документах филиала стоит код {v}.",
        "При сверке реквизитов проверили КПП {v}.",
        "Код причины постановки на учёт — {v}.",
    ],
    "MILITARY_ID": [
        "В описи личного дела указан военный билет {v}.",
        "Серию и номер военного билета переписали как {v}.",
        "В анкете реквизит военного билета — {v}.",
        "Архивист нашёл билет с номером {v}.",
        "В запросе фигурирует военный билет {v}.",
        "Проверили документ воинского учёта: {v}.",
        "Копию билета серии {v} приложили к заявлению.",
        "В карточке призывника номер билета {v}.",
        "Оператор зарегистрировал военный билет {v}.",
        "Для сверки попросили предъявить билет {v}.",
    ],
    "OGRN": [
        "В договоре ОГРН компании указан как {v}.",
        "Юрист переписал номер госрегистрации {v}.",
        "В реквизитах организации стоит ОГРН {v}.",
        "Для проверки юрлица ввели {v}.",
        "Счёт содержит регистрационный номер {v}.",
        "В карточке поставщика поле ОГРН: {v}.",
        "Бухгалтер сверила ОГРН {v}.",
        "В заявлении на изменение данных указан номер {v}.",
        "Регистрационная выписка с ОГРН {v} получена.",
        "Для договора запросили ОГРН {v}.",
    ],
    "OGRNIP": [
        "В анкете предпринимателя записан ОГРНИП {v}.",
        "Для договора сверили госномер ИП {v}.",
        "Реквизит регистрации предпринимателя — {v}.",
        "В счёте указан ОГРНИП {v}.",
        "Юрист попросил номер регистрации ИП {v}.",
        "В карточке поставщика стоит ОГРНИП {v}.",
        "Выписка предпринимателя содержит номер {v}.",
        "Бухгалтер проверил ОГРНИП {v}.",
        "Заявление ИП зарегистрировано под номером {v}.",
        "Для оплаты понадобился ОГРНИП {v}.",
    ],
    "OMS": [
        "В медицинской анкете номер полиса ОМС {v}.",
        "Регистратор сверил полис {v}.",
        "В карте пациента указано ОМС {v}.",
        "Для записи в клинику продиктовали номер {v}.",
        "На стойке попросили полис: {v}.",
        "В заявлении реквизиты медстрахования — {v}.",
        "Номер полиса обязательного страхования {v} внесли в карту.",
        "Оператор проверил ОМС {v}.",
        "В медицинском профиле записан номер {v}.",
        "Для оформления визита потребовался полис {v}.",
    ],
    "PASSPORT": [
        "В заявлении паспорт указан как {v}.",
        "Секретарь переписал серию и номер паспорта {v}.",
        "При заселении проверили паспорт {v}.",
        "В анкете реквизиты документа — {v}.",
        "Копия паспорта серии {v} поступила в отдел.",
        "Регистратор сверил паспортные данные {v}.",
        "Для договора предъявили паспорт {v}.",
        "В поле документа записано {v}.",
        "Оператор запросил номер паспорта {v}.",
        "Архивная карточка содержит паспорт {v}.",
    ],
    "PERSON": [
        "Заявку подала {v}.",
        "В письме подпись координатора: {v}.",
        "На встрече присутствовала {v}.",
        "В графике дежурств сегодня указана {v}.",
        "В списке отметили: {v}.",
        "Доклад подготовила {v}.",
        "Курьер сообщил: получатель — {v}.",
        "В списке участников значится {v}.",
        "В карточке встречи указано имя {v}.",
        "По телефону назвалась {v}.",
    ],
    "PHONE": [
        "Для связи оставили номер {v}.",
        "Курьер позвонил по телефону {v}.",
        "В подписи указан мобильный {v}.",
        "Оператор записал контактный номер {v}.",
        "Перезвонить можно по {v}.",
        "В заявке телефон получателя — {v}.",
        "Служба доставки набрала {v}.",
        "Контактный телефон для уточнений: {v}.",
        "На визитке напечатан номер {v}.",
        "В карточке клиента обновили телефон на {v}.",
    ],
    "SNILS": [
        "В кадровой анкете СНИЛС {v}.",
        "Бухгалтер сверил страховой номер {v}.",
        "Для заявления попросили СНИЛС {v}.",
        "В личной карточке указан номер {v}.",
        "Оператор проверил СНИЛС {v}.",
        "В форме страхового учёта записано {v}.",
        "Скан документа содержит номер {v}.",
        "В отдел кадров передали СНИЛС {v}.",
        "Заявление оформлено на страховой номер {v}.",
        "Для сверки продиктовали {v}.",
    ],
    "TOKEN": [
        "В заголовке авторизации передали bearer {v}.",
        "Сервис принял ключ доступа {v}.",
        "В конфигурации секрет API записан как {v}.",
        "Для сессии выдали токен {v}.",
        "Запрос подписан ключом {v}.",
        "В заголовке X-Api-Key стоит {v}.",
        "Клиент сохранил временный access token {v}.",
        "В настройке интеграции указан секрет {v}.",
        "После входа сервер вернул токен {v}.",
        "Для обновления сессии использовали {v}.",
    ],
    "URL": [
        "Инструкцию открыли по ссылке {v}.",
        "В письме указан сайт {v}.",
        "Браузер перешёл на {v}.",
        "Для записи отправили веб-адрес {v}.",
        "Страница профиля доступна здесь: {v}.",
        "Ссылку на расписание разместили как {v}.",
        "Редактор проверил адрес страницы {v}.",
        "В сообщении оставили URL {v}.",
        "На странице поддержки указан маршрут {v}.",
        "Переход ведёт на {v}.",
    ],
}

FIRST = [
    "Арина",
    "Милана",
    "Вера",
    "Лидия",
    "Ника",
    "Элина",
    "Яна",
    "Таисия",
    "Алёна",
    "Злата",
    "Ирина",
    "Марина",
    "Софья",
    "Дарья",
    "Полина",
    "Ева",
    "Кира",
    "Любава",
    "Олеся",
    "Рада",
    "Инна",
    "Галина",
    "Надежда",
    "Тамара",
    "Лариса",
    "Нелли",
    "Виолетта",
    "Зоя",
    "Людмила",
    "Валерия",
    "Ксения",
    "Ася",
    "Снежана",
    "Эмма",
    "Римма",
    "Татьяна",
    "Агата",
    "Эвелина",
    "Василиса",
    "Майя",
    "Аделина",
    "Бронислава",
    "Серафима",
    "Регина",
    "Альбина",
    "Алина",
    "Елизавета",
    "Лина",
    "Нина",
    "Раиса",
    "Капитолина",
    "Влада",
    "Жанна",
    "Светлана",
    "Екатерина",
    "Леся",
    "Аксинья",
    "Марта",
    "Ариадна",
]
LAST = [
    "Лескова",
    "Ветрова",
    "Орлова",
    "Синицына",
    "Руднева",
    "Беляева",
    "Климова",
    "Савина",
    "Туманова",
    "Ярова",
    "Луговая",
    "Зорина",
    "Крылова",
    "Громова",
    "Миронова",
    "Соколова",
    "Фомина",
    "Никитина",
    "Рябова",
    "Котова",
    "Ларина",
    "Уварова",
    "Ершова",
    "Волкова",
    "Емельянова",
    "Быкова",
    "Данилова",
    "Мельникова",
    "Цветкова",
    "Ильина",
    "Седова",
    "Тихонова",
    "Борисова",
    "Полякова",
    "Калинина",
    "Зимина",
    "Гордеева",
    "Куликова",
    "Степанова",
    "Кузьмина",
    "Назарова",
    "Баранова",
    "Федорова",
    "Макарова",
    "Жукова",
    "Доронина",
    "Горшкова",
    "Капустина",
    "Андреева",
    "Абрамова",
    "Кондратьева",
    "Трофимова",
    "Шилова",
    "Карпова",
    "Фролова",
    "Суханова",
    "Морозова",
    "Комарова",
    "Боброва",
]


def check_digit(n: str, weights: list[int], mod: int) -> int:
    x = sum(int(a) * b for a, b in zip(n, weights, strict=True)) % mod
    return x if mod != 11 or x < 10 else 0


def inn(r: random.Random, length: int) -> str:
    n = "".join(str(r.randrange(10)) for _ in range(length - (2 if length == 12 else 1)))
    if length == 10:
        return n + str(check_digit(n, [2, 4, 10, 3, 5, 9, 4, 6, 8], 11) % 10)
    d1 = check_digit(n, [7, 2, 4, 10, 3, 5, 9, 4, 6, 8], 11) % 10
    d2 = check_digit(n + str(d1), [3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8], 11) % 10
    return n + str(d1) + str(d2)


def value(label: str, r: random.Random) -> str:
    if label == "PERSON":
        first, last = r.choice(FIRST), r.choice(LAST)
        return r.choice([first + " " + last, first[0] + ". " + last, first])
    if label == "ADDRESS":
        roots = [
            "Ладо",
            "Берёзо",
            "Сосно",
            "Реч",
            "Клено",
            "Ясно",
            "Светло",
            "Верхне",
            "Озер",
            "Тихо",
            "Рябинов",
            "Лесн",
            "Камен",
            "Нагор",
            "Медвеж",
            "Вереск",
            "Орех",
            "Мшист",
            "Дальне",
            "Солнеч",
        ]
        endings = ["вск", "речье", "горье", "овск", "инка", "ово", "инск", "ов", "ево", "оград"]
        city = "г. " + r.choice(roots) + r.choice(endings)
        street = r.choice(
            [
                "ул. Тихая",
                "ул. Садовая",
                "ул. Лесная",
                "пер. Речной",
                "проспект Мира",
                "наб. Речная",
                "ул. Полевая",
                "ул. Кленовая",
                "ул. Новая",
                "ул. Заречная",
                "ул. Солнечная",
                "проезд Парковый",
            ]
        )
        return r.choice(
            [
                city,
                street + f", д. {r.randrange(1, 90)}",
                city + ", " + street + f", д. {r.randrange(1, 90)}",
                r.choice(["Россия", "Казахстан", "Финляндия", "Армения"])
                + " ("
                + city
                + ", "
                + street
                + f", д. {r.randrange(1, 90)})",
            ]
        )
    if label == "EMAIL":
        return (
            f"{r.choice(['nina', 'office', 'contact', 'editor', 'anna'])}{r.randrange(100)}"
            f"@example.{r.choice(['com', 'org', 'net'])}"
        )
    if label == "URL":
        return (
            f"https://{r.choice(['docs', 'portal', 'journal', 'events'])}"
            f".example.{r.choice(['com', 'org', 'net'])}/"
            f"{r.choice(['account', 'schedule', 'help', 'profile'])}/{r.randrange(1000, 9999)}"
        )
    if label == "IP_ADDRESS":
        return r.choice(
            [
                f"192.0.2.{r.randrange(1, 255)}",
                f"198.51.100.{r.randrange(1, 255)}",
                f"2001:db8::{r.randrange(1, 65535):x}",
            ]
        )
    if label == "PHONE":
        return r.choice(
            [
                f"+7 ({900 + r.randrange(100)}) {r.randrange(1000):03}-"
                f"{r.randrange(100):02}-{r.randrange(100):02}",
                f"8-{900 + r.randrange(100)}-{r.randrange(1000):03}-"
                f"{r.randrange(100):02}-{r.randrange(100):02}",
            ]
        )
    if label == "INN":
        return inn(r, r.choice([10, 12]))
    if label == "CVC":
        return str(r.randrange(1000, 10000) if r.randrange(4) == 0 else r.randrange(100, 1000))
    if label == "CREDIT_CARD":
        p = "4" + "".join(str(r.randrange(10)) for _ in range(14))
        ds = [int(c) for c in p]
        for i in range(len(ds) - 1, -1, -2):
            ds[i] *= 2
            ds[i] -= 9 if ds[i] > 9 else 0
        return p + str((-sum(ds)) % 10)
    if label == "SNILS":
        n = "".join(str(r.randrange(10)) for _ in range(9))
        s = sum(int(c) * (9 - i) for i, c in enumerate(n))
        d = s if s < 100 else (s % 101) % 100
        return f"{n[:3]}-{n[3:6]}-{n[6:]} {d:02}"
    formats = {
        "BIRTH_CERTIFICATE": lambda: (
            f"{r.choice(['I', 'II', 'IV', 'V', 'VIII'])}-"
            f"{r.choice(['ЛМ', 'РТ', 'КН', 'АВ'])} № {r.randrange(100000, 999999)}"
        ),
        "DRIVER_LICENSE": lambda: (
            f"{r.randrange(10, 99)} {r.randrange(10, 99)} {r.randrange(100000, 999999)}"
        ),
        "KPP": lambda: f"{r.randrange(100000000, 999999999)}",
        "MILITARY_ID": lambda: (
            f"{r.choice(['АБ', 'КН', 'РТ', 'МВ'])} {r.randrange(1000000, 9999999)}"
        ),
        "OGRN": lambda: f"{r.randrange(1000000000000, 9999999999999)}",
        "OGRNIP": lambda: f"{r.randrange(100000000000000, 999999999999999)}",
        "OMS": lambda: f"{r.randrange(1000000000000000, 9999999999999999)}",
        "PASSPORT": lambda: f"{r.randrange(1000, 9999)} {r.randrange(100000, 999999)}",
        "TOKEN": lambda: (
            f"{r.choice(['eyJ', 'key', 'tok', 'sess'])}_"
            f"{r.randrange(10000000, 99999999)}_{r.choice(['Qm4', 'Ax7', 'Lp2'])}"
        ),
    }
    return formats[label]()


def record(
    rid: str, scenario: str, chunks: list[tuple[str, str | None]], template_id: str, seed: int
) -> dict:
    text = ""
    entities = []
    for s, label in chunks:
        start = len(text)
        text += s
        if label:
            entities.append(
                {"start": start, "end": len(text), "text": s, "type": label, "native_type": label}
            )
    return {
        "id": f"syn-v3/{rid}",
        "text": text,
        "source": "synthetic_v3",
        "source_revision": REVISION,
        "original_split": "synthetic",
        "original_id": rid,
        "domain": None,
        "entities": entities,
        "has_entities": bool(entities),
        "split": "train",
        "label_scope": LABELS.copy(),
        "native_label_scope": LABELS.copy(),
        "native_annotation": "synthetic_v3_authored",
        "generation_method": "authored_templates",
        "template_id": template_id,
        "scenario": scenario,
        "seed": seed,
        "main_label": next((e["type"] for e in entities), None),
    }


def build(seed: int) -> tuple[list[dict], dict]:
    r = random.Random(seed)
    rows = []
    pattern_counts = Counter()
    positive_counts = Counter()
    for label in LABELS:
        frames = FRAMES[label]
        used_values = set()
        if len(frames) < 10:
            raise ValueError(f"Insufficient authored frames: {label}")
        for i in range(100 if label in {"PERSON", "ADDRESS"} else 50):
            frame_idx = i % 10
            template = f"{label.lower()}_frame_{frame_idx + 1:02}"
            if label == "ADDRESS" and i % 10 == 0:
                template = "address_narrative_pair"
            val = value(label, r)
            while val in used_values:
                val = value(label, r)
            used_values.add(val)
            frame = frames[frame_idx]
            # Add independent entities to 25% of positives, maintaining complete annotation.
            chunks = []
            before, after = frame.split("{v}")
            chunks.extend([(before, None), (val, label), (after, None)])
            if label == "PERSON" and i % 4 == 0:
                other = value("PERSON", r)
                chunks.extend([("\nВторая запись: ", None), (other, "PERSON")])
            if label == "ADDRESS" and i % 10 == 0:
                city1 = value("ADDRESS", r)
                city2 = value("ADDRESS", r)
                chunks = [
                    ("Маршрут проходит из ", None),
                    (city1, "ADDRESS"),
                    (" в ", None),
                    (city2, "ADDRESS"),
                ]
            if i % 4 == 0 and label == "ADDRESS":
                chunks.extend([(" Контакт для уточнения: ", None), (value("EMAIL", r), "EMAIL")])
            if i % 4 == 0 and label not in {"PERSON", "ADDRESS"}:
                other = "EMAIL" if label != "EMAIL" else "PHONE"
                extra = value(other, r)
                chunks.extend([(" Контакт для уточнения: ", None), (extra, other)])
            rows.append(
                record(f"p-{label.lower()}-{i + 1:03}", label.lower(), chunks, template, seed)
            )
            pattern_counts[template] += 1
            positive_counts[label] += 1
    negatives = []
    for pattern_index, item in enumerate(NEGATIVE_PATTERNS):
        scenario, template = item
        for _ in range(3 if len(negatives) < 120 else 2):
            fills = {
                "n": str(r.randrange(1024, 10000) if "port" in scenario else r.randrange(1, 29)),
                "amount": str(r.randrange(1, 100)),
                "hour": f"{r.randrange(8, 20):02}",
                "minute": f"{r.randrange(60):02}",
                "version": f"{r.randrange(1, 9)}.{r.randrange(10)}.{r.randrange(10, 99)}",
                "code": f"{r.choice(['QZ', 'RM', 'TK'])}-{r.randrange(1000, 9999)}",
                "day": str(r.randrange(1, 29)),
                "month": f"{r.randrange(1, 13):02}",
                "year": str(r.randrange(2020, 2027)),
            }
            text = template.format(**fills)
            negatives.append(
                record(
                    f"n-{len(negatives) + 1:03}",
                    scenario,
                    [(text, None)],
                    f"negative_frame_{pattern_index + 1:02}",
                    seed,
                )
            )
    if len(negatives) < 200:
        raise ValueError(
            f"Need at least 80 negative patterns and 200 rows; "
            f"got {len(negatives)} from {len(NEGATIVE_PATTERNS)}"
        )
    rows.extend(negatives[:200])
    r.shuffle(rows)
    return rows, {
        "positive_counts": dict(positive_counts),
        "negative_pattern_count": len(NEGATIVE_PATTERNS),
        "negative_rows": len(negatives[:200]),
        "template_reuse_counts": dict(pattern_counts),
    }


def validate(rows: list[dict]) -> None:
    if len(rows) != 1250 or len({x["text"] for x in rows}) != len(rows):
        raise ValueError("Expected 1250 unique records")
    main = Counter(x["main_label"] for x in rows if x["entities"])
    if (
        main["PERSON"] != 100
        or main["ADDRESS"] != 100
        or any(main[x] != 50 for x in LABELS if x not in {"PERSON", "ADDRESS"})
    ):
        raise ValueError(f"Main-label distribution: {main}")
    if sum(bool(x["entities"]) for x in rows) != 1050:
        raise ValueError("Expected 1050 positives")
    by_label = Counter(e["type"] for x in rows for e in x["entities"])
    for x in rows:
        last = 0
        for e in x["entities"]:
            a, b = e["start"], e["end"]
            if (
                not last <= a < b <= len(x["text"])
                or x["text"][a:b] != e["text"]
                or e["type"] not in LABELS
            ):
                raise ValueError(f"Bad span {x['id']}: {e}")
            last = b
        found = [
            m
            for m in re.finditer(
                r"(?<![\w@])(?:\+7[\s()-]*\d{3}[\s()-]*\d{2,3}[\s-]*\d{2}[\s-]*\d{2}|8-\d{3}-\d{3}-\d{2}-\d{2}|\d{3}-\d{3}-\d{3}\s\d{2})(?!\w)",
                x["text"],
            )
        ]
        for m in found:
            if not any(
                e["start"] == m.start() and e["end"] == m.end() and e["type"] in {"PHONE", "SNILS"}
                for e in x["entities"]
            ):
                raise ValueError(f"Unannotated phone/SNILS shape in {x['id']}")
    if any(by_label[x] < 50 for x in LABELS):
        raise ValueError(f"Span counts: {by_label}")
