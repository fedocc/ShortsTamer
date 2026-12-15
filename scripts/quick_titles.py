"""Generate a small, title-only lookup table from the project's tracked manifests."""
import json
from pathlib import Path
import re

MANIFESTS = Path(__file__).resolve().parents[1] / "data" / "manifests"

# Original title -> Russian display name followed by exact search variants.
# Keep remakes under the same name. The resolver must distinguish them by year.
ALIASES = {
    "The Simpsons": "Симпсоны|Симсоны|Симпсони|Симпсоны сериал|Simpsons|The Simpons",
    "Family Guy": "Гриффины|Грифины|Гриффины сериал",
    "American Dad!": "Американский папаша|Американский папа",
    "Futurama": "Футурама|Футуррама",
    "South Park": "Южный парк|Саус Парк",
    "Rick and Morty": "Рик и Морти|Рик энд Морти|Rick & Morty|Рик и Мортти",
    "Gravity Falls": "Гравити Фолз|Гравити Фолс|Гравити Фоллз",
    "BoJack Horseman": "Конь БоДжек|Конь БоДжэк",
    "Bob's Burgers": "Закусочная Боба|Бургеры Боба",
    "SpongeBob SquarePants": "Губка Боб Квадратные Штаны|Губка Боб|Спанч Боб|Спонж Боб|SpongeBob",
    "DuckTales": "Утиные истории",
    "Samurai Jack": "Самурай Джек",
    "The Legend of Korra": "Легенда о Корре|Аватар Легенда о Корре",
    "Avatar: The Last Airbender": "Аватар. Легенда об Аанге|Легенда об Аанге",
    "Naruto": "Наруто",
    "One Punch Man": "Ванпанчмен|Ванпанчман",
    "Demon Slayer: Kimetsu no Yaiba": "Клинок, рассекающий демонов",
    "My Hero Academia": "Моя геройская академия",
    "Breaking Bad": "Во все тяжкие|Во все тяжкии|Брейкинг Бэд",
    "Better Call Saul": "Лучше звоните Солу|Лучше звоните Соулу",
    "The Sopranos": "Клан Сопрано|Сопрано",
    "Peaky Blinders": "Острые козырьки|Острые козырки",
    "The Boys": "Пацаны|Пацаны сериал",
    "The Office": "Офис",
    "Friends": "Друзья",
    "Scrubs": "Клиника",
    "How I Met Your Mother": "Как я встретил вашу маму|Как я встретил твою маму",
    "The Big Bang Theory": "Теория большого взрыва|Big Bang Theory",
    "Young Sheldon": "Детство Шелдона|Юный Шелдон|Молодой Шелдон",
    "Two and a Half Men": "Два с половиной человека|Два с половиной мужчины",
    "Modern Family": "Американская семейка",
    "Brooklyn Nine-Nine": "Бруклин 9-9|Бруклин девять девять|Brooklyn 99",
    "Parks and Recreation": "Парки и зоны отдыха",
    "Community": "Сообщество",
    "The IT Crowd": "Компьютерщики",
    "Ted Lasso": "Тед Лассо|Тэд Лассо",
    "It's Always Sunny in Philadelphia": "В Филадельфии всегда солнечно",
    "Misfits": "Отбросы",
    "House": "Доктор Хаус|House MD|Dr House",
    "The Good Doctor": "Хороший доктор",
    "Grey's Anatomy": "Анатомия страсти",
    "The Mentalist": "Менталист",
    "Lie to Me": "Обмани меня|Теория лжи",
    "Suits": "Форс-мажоры",
    "Dexter": "Декстер",
    "Sherlock": "Шерлок",
    "True Detective": "Настоящий детектив",
    "The Rookie": "Новобранец|Новичок",
    "Prison Break": "Побег|Побег из тюрьмы",
    "Fargo": "Фарго",
    "Money Heist": "Бумажный дом|La Casa de Papel",
    "Shameless": "Бесстыжие|Бесстыдники",
    "House of Cards": "Карточный домик",
    "The Walking Dead": "Ходячие мертвецы|Walking Dead",
    "The Last of Us": "Одни из нас|Ласт оф ас",
    "Supernatural": "Сверхъестественное|Сверхестественное",
    "The Vampire Diaries": "Дневники вампира",
    "The X-Files": "Секретные материалы",
    "Lost": "Остаться в живых",
    "Doctor Who": "Доктор Кто",
    "The Mandalorian": "Мандалорец",
    "Game of Thrones": "Игра престолов|Игры престолов|Игра пристолов",
    "House of the Dragon": "Дом Дракона",
    "Vikings": "Викинги",
    "The Last Kingdom": "Последнее королевство",
    "The Lord of the Rings: The Rings of Power": "Властелин колец. Кольца власти|Кольца власти",
    "Wednesday": "Уэнсдей|Уэнсдэй|Уэнздей|Венздей",
    "Stranger Things": "Очень странные дела",
    "Squid Game": "Игра в кальмара|Игра в кальмар",
    "Black Mirror": "Чёрное зеркало",
    "Twin Peaks": "Твин Пикс",
    "Mr. Robot": "Мистер Робот",
    "Severance": "Разделение",
    "Westworld": "Мир Дикого Запада",
    "The Shawshank Redemption": "Побег из Шоушенка",
    "The Godfather": "Крёстный отец",
    "The Godfather Part II": "Крёстный отец 2|Крёстный отец часть 2|The Godfather 2",
    "Pulp Fiction": "Криминальное чтиво",
    "Fight Club": "Бойцовский клуб",
    "The Beekeeper": "Пчеловод|Пчеловод фильм|Beekeeper",
    "Saw": "Пила: Игра на выживание|Пила|Пила 1|Saw 1|Пила I|Saw I",
    "The Matrix": "Матрица|Matrix",
    "Interstellar": "Интерстеллар|Интерстелар|Интерстеллер|Interstelar",
    "Inception": "Начало",
    "Titanic": "Титаник",
    "Dune": "Дюна",
    "Deadpool": "Дэдпул|Дедпул",
    "Avengers: Endgame": "Мстители. Финал",
    "Iron Man 3": "Железный человек 3",
    "Avatar: The Way of Water": "Аватар. Путь воды|Аватар 2|Avatar 2",
    "Harry Potter and the Sorcerer's Stone": "Гарри Поттер и философский камень|Harry Potter and the Philosopher's Stone",
    "Home Alone": "Один дома",
    "Groundhog Day": "День сурка",
    "The Terminator": "Терминатор",
    "Alien": "Чужой",
    "Oppenheimer": "Оппенгеймер|Опенгеймер",
    "Barbie": "Барби",
    "The Good, the Bad and the Ugly": "Хороший, плохой, злой",
    "Once Upon a Time in America": "Однажды в Америке",
    "One Flew Over the Cuckoo's Nest": "Пролетая над гнездом кукушки",
    "Taxi Driver": "Таксист",
    "Casablanca": "Касабланка",
    "Rear Window": "Окно во двор",
    "Sherlock Holmes": "Шерлок Холмс",
    "Jaws": "Челюсти",
    "Life of Pi": "Жизнь Пи",
    "Now You See Me": "Иллюзия обмана",
    "Brother": "Брат",
    "Brother 2": "Брат 2",
    "White Sun of the Desert": "Белое солнце пустыни",
    "Operation 'Y' & Shurik's Other Adventures": "Операция «Ы» и другие приключения Шурика|Операция Ы",
    "The Mystery of the Third Planet": "Тайна третьей планеты",
    "Frozen": "Холодное сердце",
    "Monsters, Inc.": "Корпорация монстров",
}


def build():
    """Each row contains IMDb ID, English title, film year (null for a series), aliases."""
    catalog = {}

    def add(key, title, year=None):
        if not re.fullmatch(r"tt\d{7,12}", key) or not title:
            raise ValueError(f"Invalid catalog entry {key!r}")
        row = [key, title, year]
        if title in ALIASES:
            row.extend(ALIASES[title].split("|"))
        if catalog.setdefault(key, row) != row:
            raise ValueError(f"Inconsistent catalog entry {key!r}")

    with (MANIFESTS / "ru-diverse-corpus-selection-2026-11-19.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            item = json.loads(line)
            if item["is_adult"] != "0":
                continue
            if item["title_type"] == "tvEpisode":
                if item["series_title"]:
                    add(item["series_imdb_id"], item["series_title"])
            else:
                add(item["imdb_id"], item["title"], item["year"])

    # Also use the checked examples from the demo and the extra TVmaze shows
    # in the scene gallery. Only include names with a curated Russian alias.
    for movie in json.loads((MANIFESTS / "defense-posters.json").read_text(encoding="utf-8")):
        if movie["imdb_id"] not in catalog and movie["title"] in ALIASES:
            add(movie["imdb_id"], movie["title"], movie["year"])
    for key, _, title, *_ in json.loads((MANIFESTS / "series-scenes-v2.json").read_text(encoding="utf-8"))["posters"]:
        if key not in catalog and title in ALIASES:
            add(key, title)

    # Two additional title/year pairs checked against the public IMDb title
    # pages. The links use these title IDs, never the ID of a Short.
    add("tt15314262", "The Beekeeper", 2024)
    add("tt0387564", "Saw", 2004)

    missing = ALIASES.keys() - {row[1] for row in catalog.values()}
    if missing:
        raise ValueError(f"Unmatched aliases: {sorted(missing)}")
    return list(catalog.values())
