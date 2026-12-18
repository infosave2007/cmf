//! Conservative checks for the supported operation set. These are vetoes,
//! not an alternate op/column classifier. A method must still pass FCD,
//! project scoping, schema and tool checks. Not a security boundary.
use crate::field::{Labels, Schema};
use std::collections::HashSet;

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .replace('ё', "е")
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

/// Adds a word of [`words`] to a list that keeps the spelling of the question:
/// "дешевые" is there already when the question says "дешёвые".
pub(crate) fn add(list: &mut Vec<String>, word: String) {
    if !list.iter().any(|w| w.replace('ё', "е") == word) {
        list.push(word);
    }
}

/// Numbers written as words, "one" aside: ranks and subsets such as "the second
/// largest" or "two shops" need rows the table method does not select.
fn number(word: &str) -> bool {
    const ENDINGS: [&str; 22] = [
        "ой", "ый", "ий", "ая", "ья", "ое", "ье", "ого", "ьего", "ому", "ьему", "ом", "ьем", "ую",
        "ью", "ые", "ьи", "ых", "ьих", "ьей", "ым", "ьим",
    ];
    matches!(
        word,
        "two"
            | "three"
            | "four"
            | "five"
            | "six"
            | "seven"
            | "eight"
            | "nine"
            | "ten"
            | "eleven"
            | "twelve"
            | "twenty"
            | "hundred"
            | "thousand"
            | "dozen"
            | "half"
            | "twice"
            | "second"
            | "third"
            | "fourth"
            | "fifth"
            | "sixth"
            | "seventh"
            | "eighth"
            | "ninth"
            | "tenth"
            | "два"
            | "две"
            | "двух"
            | "двум"
            | "двумя"
            | "три"
            | "трех"
            | "трем"
            | "четыре"
            | "четырех"
            | "пять"
            | "пяти"
            | "шесть"
            | "шести"
            | "семь"
            | "семи"
            | "восемь"
            | "восьми"
            | "девять"
            | "девяти"
            | "десять"
            | "десяти"
            | "двадцать"
            | "сто"
            | "тысяча"
            | "дюжина"
            | "половина"
            | "половину"
            | "оба"
            | "обе"
            | "обоих"
            | "обеих"
            | "вдвое"
            | "втрое"
    ) || [
        "втор",
        "трет",
        "четверт",
        "пят",
        "шест",
        "седьм",
        "восьм",
        "девят",
        "десят",
    ]
    .iter()
    .any(|stem| {
        word.strip_prefix(stem)
            .is_some_and(|e| ENDINGS.contains(&e))
    })
}

/// Forms that always pick one row. "Больше всего" is not here: it also opens
/// other phrases.
fn superlative(word: &str) -> bool {
    matches!(
        word,
        "most"
            | "fewest"
            | "least"
            | "largest"
            | "biggest"
            | "greatest"
            | "highest"
            | "smallest"
            | "lowest"
            | "maximum"
            | "minimum"
    ) || ["наибол", "наимен", "максим", "миним"]
        .iter()
        .any(|stem| word.starts_with(stem))
        || samyj(word)
}

/// "Самый" and its forms: the adjective comes next.
fn samyj(word: &str) -> bool {
    word.strip_prefix("сам").is_some_and(|e| {
        matches!(
            e,
            "ый" | "ая" | "ое" | "ые" | "ого" | "ой" | "ому" | "ом" | "ую" | "ых" | "ым"
        )
    })
}

/// A degree of a property: "oldest", "better", "старейший", "лучше". The word
/// bank takes it for a plain word, since layer 7 puts it beside "largest". The
/// superlatives of number are a closed class, so any other one asks for what
/// no column holds, unless the schema or a lesson names it.
pub(crate) fn property(word: &str) -> bool {
    (word.ends_with("est")
        || ["worst", "better", "worse"].contains(&word)
        || ["ейш", "айш"].iter().any(|s| word.contains(s))
        || ["лучш", "худш", "хуже"].iter().any(|s| word.starts_with(s)))
        && !superlative(word)
        && !word.starts_with("крупнейш")
}

/// "By number of pupils", "по числу учеников": the question says what decides,
/// so a property word before it ("the fullest") adds no condition.
pub(crate) fn criterion(q: &str) -> bool {
    let terms = words(q);
    let terms: Vec<_> = terms.iter().filter(|w| *w != "the").collect();
    terms.windows(3).any(|w| {
        w[0] == "by" && matches!(w[1].as_str(), "number" | "count" | "amount") && w[2] == "of"
    }) || terms
        .windows(2)
        .any(|w| w[0] == "по" && matches!(w[1].as_str(), "числу" | "количеству"))
}

/// What the columns count: the words of each label before its preposition, so
/// "rowers in the club" counts rowers and the club stays the row's own word.
fn counted(schema: &Schema) -> HashSet<String> {
    let place = |w: &String| {
        matches!(
            w.as_str(),
            "in" | "on"
                | "at"
                | "per"
                | "for"
                | "from"
                | "by"
                | "to"
                | "with"
                | "inside"
                | "в"
                | "во"
                | "на"
                | "за"
                | "по"
                | "у"
                | "из"
                | "от"
                | "для"
                | "к"
                | "с"
        )
    };
    let article = |w: &String| matches!(w.as_str(), "the" | "all" | "of" | "and" | "each" | "и");
    [&schema.ru, &schema.en]
        .into_iter()
        .flat_map(|l| [&l.a, &l.b, &l.mul])
        .flat_map(|label| words(label).into_iter().take_while(|w| !place(w)))
        .filter(|w| !article(w))
        .collect()
}

/// Stems of the entity's name.
pub(crate) fn whole(schema: &Schema) -> HashSet<String> {
    let names = [&schema.ru, &schema.en];
    names.iter().flat_map(|l| tokens(&l.entity)).collect()
}

/// The words of `text` with every full name of the entity blanked: "яхт" of
/// "в самом большом яхт-клубе" names the club, not the yachts.
fn beside(text: &str, schema: &Schema) -> Vec<String> {
    let mut terms = words(text);
    for label in [&schema.ru, &schema.en] {
        let name: Vec<_> = words(&label.entity).iter().map(|w| root(w)).collect();
        let n = name.len().max(1);
        for i in 0..(terms.len() + 1).saturating_sub(n) {
            if terms[i..i + n]
                .iter()
                .map(|w| root(w))
                .eq(name.iter().cloned())
            {
                terms[i..i + n].fill(String::new());
            }
        }
    }
    terms
}

/// Adjectives on a counted thing: "the largest rooms", "cheaper apples" and
/// "самые крупные яблоки" ask how each one is, the table holds how many there are.
pub(crate) fn sizes(q: &str, schema: &Schema) -> Vec<String> {
    let exact = counted(schema);
    let stems = exact.iter().map(|w| root(w)).collect();
    // A comma parts the two: "самый тонкий, страниц меньше всего".
    q.split([',', '.', ':', '(', ')', '—'])
        .flat_map(|clause| sized(&beside(clause, schema), &exact, &stems))
        .collect()
}

fn sized(terms: &[String], exact: &HashSet<String>, stems: &HashSet<String>) -> Vec<String> {
    let at = |i: usize| terms.get(i).map_or("", String::as_str);
    let unit = |i: usize| stems.contains(&root(at(i)));
    let count = |w: &str| {
        matches!(
            w,
            "count" | "counts" | "number" | "total" | "amount" | "figure"
        )
    };
    let other = |w: &str| {
        matches!(
            w,
            "fewer"
                | "number"
                | "other"
                | "another"
                | "per"
                | "over"
                | "under"
                | "after"
                | "either"
                | "together"
                | "ever"
                | "whether"
        )
    };
    let degree = |w: &str| {
        matches!(
            w,
            "largest" | "biggest" | "greatest" | "highest" | "smallest" | "lowest"
        ) || w.is_ascii() && w.ends_with("er") && !other(w)
    };
    let sup = |w: &str| {
        let stems = ["наибольш", "наименьш", "крупнейш"];
        stems.iter().any(|s| w.starts_with(s))
    };
    (0..terms.len())
        .filter_map(|i| match at(i) {
            w if degree(w) && exact.contains(at(i + 1)) && !count(at(i + 2)) => Some(w),
            w if samyj(w) && unit(i + 2) => Some(at(i + 1)),
            w if sup(w) && unit(i + 1) => Some(w),
            _ => None,
        })
        .map(String::from)
        .collect()
}

/// Whether the question names a counted column, or a word a lesson taught.
pub(crate) fn names_column(q: &str, schema: &Schema, taught: &HashSet<&str>) -> bool {
    let stems: HashSet<_> = counted(schema).iter().map(|w| root(w)).collect();
    beside(q, schema).iter().any(|w| stems.contains(&root(w)))
        || words(q).iter().any(|w| taught.contains(w.as_str()))
}

/// The word a lesson has to teach when the question names no column: "Which
/// school is the largest?" — the largest by what?
pub(crate) fn pivot(q: &str) -> Option<String> {
    let terms = words(q);
    let i = terms.iter().position(|w| superlative(w));
    i.and_then(|i| terms.get(if samyj(&terms[i]) { i + 1 } else { i }))
        .or(terms.last())
        .cloned()
}

pub(crate) fn conditional(q: &str) -> bool {
    words(q).iter().any(|w| w == "if" || w == "если")
}

pub(crate) fn supported(q: &str) -> bool {
    // No row filters, edits, hypothetical arithmetic, percentiles or means.
    if q.contains([';', '=', '<', '>', '%', '|', '\n', '\r']) {
        return false;
    }
    let terms = words(q);
    // A table method always consumes every row. Ranges, subsets and
    // numerical thresholds must not turn into an unfiltered aggregate.
    if terms
        .iter()
        .any(|w| w.chars().any(char::is_numeric) && w != "1" || number(w))
        || terms.windows(2).any(|pair| match pair[0].as_str() {
            "over" => !matches!(pair[1].as_str(), "all" | "every" | "each" | "the" | "these"),
            "at" => pair[1] == "least",
            "выше" | "ниже" | "свыше" | "до" => true,
            _ => false,
        })
    {
        return false;
    }
    !terms.iter().any(|s| {
        matches!(
            s.as_str(),
            "excluding"
                | "exclude"
                | "except"
                | "ignore"
                | "without"
                | "unless"
                | "only"
                | "skip"
                | "filter"
                | "between"
                | "minus"
                | "plus"
                | "compare"
                | "than"
                | "under"
                | "within"
                | "not"
                | "above"
                | "below"
                | "delete"
                | "drop"
                | "remove"
                | "update"
                | "insert"
                | "run"
                | "execute"
                | "write"
                | "average"
                | "mean"
                | "median"
                | "ratio"
                | "percent"
                | "percentile"
                | "difference"
                | "без"
                | "кроме"
                | "только"
                | "минус"
                | "плюс"
                | "не"
                | "помимо"
                | "между"
                | "либо"
                | "заодно"
                | "вместо"
        ) || [
            "исключ",
            "отфильтр",
            "удал",
            "запуст",
            "выполни",
            "перезапи",
            "сравни",
            "средн",
            "медиан",
            "процент",
            "разниц",
            "пропуст",
        ]
        .iter()
        .any(|p| s.starts_with(p))
    })
}

// Deliberately small inflection matching for evidence, not translation.
fn root(s: &str) -> String {
    if s.is_ascii() {
        if s.len() > 4
            && let Some(stem) = s.strip_suffix("ies")
        {
            return format!("{stem}y");
        }
        if s.len() > 4
            && ["xes", "ches", "shes", "sses"]
                .iter()
                .any(|t| s.ends_with(t))
        {
            return s[..s.len() - 2].to_owned();
        }
        if s.len() > 3 && !s.ends_with("ss") {
            return s.strip_suffix('s').unwrap_or(s).to_owned();
        }
        return s.to_owned();
    }
    for suffix in [
        "иями", "ами", "ями", "ого", "его", "ому", "ему", "ыми", "ими", "ах", "ях", "ом", "ем",
        "ым", "им", "ов", "ев", "ам", "ям", "ая", "яя", "ые", "ие", "ий", "ой", "ый", "их", "ых",
        "ей", "ую", "а", "я", "ы", "и", "у", "ю", "е", "о", "ь",
    ] {
        if let Some(stem) = s.strip_suffix(suffix)
            && stem.chars().count() >= 3
        {
            // станция / станции / станций share one stem.
            let short = stem.strip_suffix('и').unwrap_or(stem);
            return if short.chars().count() >= 3 {
                short
            } else {
                stem
            }
            .to_owned();
        }
    }
    s.to_owned()
}

/// Two stems of one word which the suffixes alone do not join: "яиц" and
/// "яйца", "посылок" and "посылки" with its fleeting vowel.
pub(crate) fn kin(a: &str, b: &str) -> bool {
    let full = |s: &str| s.replace('й', "и");
    let short = |s: &str| {
        let mut s: Vec<_> = full(s).chars().collect();
        let at = s.len().wrapping_sub(2);
        if matches!(s.get(at), Some('о' | 'е')) {
            s.remove(at);
        }
        s.into_iter().collect::<String>()
    };
    full(a) == full(b) || short(a) == full(b) || full(a) == short(b)
}

pub(crate) fn tokens(s: &str) -> Vec<String> {
    words(s)
        .iter()
        .filter(|s| s.chars().count() > 2)
        .map(|s| root(s))
        .collect()
}

fn mentions(query: &[String], label: &str) -> bool {
    let terms = tokens(label);
    !terms.is_empty() && terms.iter().all(|w| query.contains(w))
}

/// A full entity phrase may disambiguate a weak vector match. Conflicting
/// entities and partial compounds are not sufficient for auto-execution.
pub(crate) enum Entity {
    Unique(usize),
    Semantic,
    Ambiguous,
}
pub(crate) fn entity<'a>(
    q: &str,
    schemas: impl Iterator<Item = &'a Schema>,
    best: Option<usize>,
) -> Entity {
    let query = tokens(q);
    let mut found = None;
    let mut partial = false;
    for (i, schema) in schemas.enumerate() {
        for labels in [&schema.ru, &schema.en] {
            if mentions(&query, &labels.entity) {
                if found.is_some_and(|j| j != i) {
                    return Entity::Ambiguous;
                }
                found = Some(i);
            } else if best == Some(i) {
                let name = tokens(&labels.entity);
                if name.len() > 1 && name.iter().any(|t| query.contains(t)) {
                    partial = true;
                }
            }
        }
    }
    match found {
        Some(i) => Entity::Unique(i),
        None if partial => Entity::Ambiguous,
        None => Entity::Semantic,
    }
}

/// Reject a contradictory *unambiguous* reference, including "units in
/// one <entity>" vs "units per <group>" and the sum of "the largest" row.
/// Do not silently swap columns.
pub(crate) fn compatible(q: &str, schema: &Schema, op: &str, role: &str) -> bool {
    let query = tokens(q);
    let terms = words(q);
    if op == "sum" && terms.iter().any(|w| superlative(w)) {
        return false;
    }
    // "in one carton" is a rate, "in one poultry farm" is a total.
    let whole: Vec<_> = [&schema.ru, &schema.en]
        .iter()
        .flat_map(|l| tokens(&l.entity))
        .collect();
    let rate = terms.iter().any(|t| {
        matches!(
            t.as_str(),
            "per" | "each" | "every" | "каждом" | "каждый" | "каждого"
        )
    }) || terms.windows(2).any(|pair| {
        matches!(
            pair[0].as_str(),
            "one"
                | "single"
                | "один"
                | "одна"
                | "одно"
                | "одном"
                | "одной"
                | "одну"
                | "одного"
        ) && !whole.contains(&root(&pair[1]))
    });
    let contradicts = |l: &Labels| {
        let group = mentions(&query, &l.a);
        let units = mentions(&query, &l.mul);
        if group && !units {
            return role != "a" && !mentions(&query, &l.b) && !rate;
        }
        if units && !group {
            if role == "a" {
                return true;
            }
            if role == "b" && !rate && !mentions(&query, &l.b) {
                // An explicit total or reference to the whole entity is
                // not a rate. Ambiguous paraphrases use the FCD decision.
                return mentions(&query, &l.entity)
                    || terms.iter().any(|s| {
                        matches!(
                            s.as_str(),
                            "total" | "combined" | "всего" | "суммарно" | "вместе"
                        )
                    });
            }
        }
        false
    };
    role != "other" && !contradicts(&schema.ru) && !contradicts(&schema.en)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn garden() -> Schema {
        Schema {
            project: "example".into(),
            topic: "garden".into(),
            a: "plants".into(),
            b: "rate".into(),
            ru: Labels {
                entity: "зимний сад".into(),
                a: "деревья".into(),
                b: "плоды на одном дереве".into(),
                mul: "плоды".into(),
            },
            en: Labels {
                entity: "winter garden".into(),
                a: "trees".into(),
                b: "fruits per tree".into(),
                mul: "fruits".into(),
            },
        }
    }
    #[test]
    fn a_word_is_listed_once_in_the_spelling_of_the_question() {
        let mut list = vec!["дешёвые".to_string()];
        add(&mut list, "дешевые".into());
        add(&mut list, "старые".into());
        assert_eq!(list, ["дешёвые", "старые"]);
    }

    #[test]
    fn scope_and_columns() {
        let s = garden();
        assert!(matches!(
            entity("summer garden", [&s].into_iter(), Some(0)),
            Entity::Ambiguous
        ));
        assert!(matches!(
            entity("winter gardens", [&s].into_iter(), None),
            Entity::Unique(0)
        ));
        assert!(!compatible(
            "How many trees in the winter garden?",
            &s,
            "max",
            "b"
        ));
        assert!(!compatible("Сколько всего плодов?", &s, "max", "a"));
        assert!(compatible("How many fruits per tree?", &s, "max", "b"));
        // One group is a rate, one entity is a total.
        assert!(compatible("Most fruits in one tree?", &s, "max", "b"));
        assert!(compatible(
            "Сколько максимум плодов на одном дереве?",
            &s,
            "max",
            "b"
        ));
        assert!(!compatible(
            "Most fruits in one winter garden?",
            &s,
            "max",
            "b"
        ));
        for (a, b) in [
            ("company", "companies"),
            ("box", "boxes"),
            ("общежитие", "общежитий"),
            ("станция", "станций"),
            ("станции", "станциях"),
        ] {
            assert_eq!(root(a), root(b), "{a} {b}");
        }
        assert!(supported("What is the largest number of trees?"));
        assert!(supported("How many trees if we add up one by one?"));
        assert!(conditional("Сколько, если сложить?") && !conditional("Сколько всего?"));
        let total = "Сколько плодов в самом крупном зимнем саду?";
        assert!(compatible(total, &s, "max", "mul") && !compatible(total, &s, "sum", "mul"));
        assert!(compatible("Сколько всего плодов?", &s, "sum", "mul"));
        for w in [
            "oldest",
            "cheapest",
            "best",
            "worst",
            "better",
            "fullest",
            "лучше",
            "старейшая",
            "высочайшие",
        ] {
            assert!(property(w), "{w}");
        }
        for w in [
            "most",
            "least",
            "fewest",
            "largest",
            "lowest",
            "fewer",
            "trees",
            "самые",
            "крупнейшая",
        ] {
            assert!(!property(w), "{w}");
        }
        for (q, word) in [
            ("Which winter garden has the largest fruits?", "largest"),
            ("Which winter garden has the smallest trees?", "smallest"),
            ("Which winter garden has cheaper fruits?", "cheaper"),
            ("В каком зимнем саду самые крупные плоды?", "крупные"),
            ("В каком зимнем саду наибольшие деревья?", "наибольшие"),
        ] {
            assert_eq!(sizes(q, &s), [word], "{q}");
        }
        for q in [
            "Which winter garden has the largest number of fruits?",
            "Which winter garden has the largest fruits total?",
            "Which winter garden has fewer trees?",
            "Какой зимний сад самый тенистый, деревьев больше всего?",
            "Which is the largest winter garden by fruits?",
            "В каком зимнем саду самое большое число плодов?",
            "Какой зимний сад самый большой по числу деревьев?",
        ] {
            assert!(
                sizes(q, &s).is_empty() && names_column(q, &s, &HashSet::new()),
                "{q}"
            );
        }
        assert!(criterion(
            "Which garden is the fullest by the number of trees?"
        ));
        assert!(criterion("Какой сад богаче по числу деревьев?"));
        assert!(!criterion("Which garden is the fullest?"));
        for (a, b) in [("яиц", "яйца"), ("посылок", "посылки"), ("лодок", "лодки")]
        {
            assert!(kin(&root(a), &root(b)) && root(a) != root(b), "{a} {b}");
        }
        assert!(!kin("pear", "apple") && !kin("груш", "груз"));
        let mut club = garden();
        club.ru.entity = "яхт-клуб".into();
        club.ru.mul = "яхты".into();
        let none = HashSet::new();
        assert!(names_column(
            "Сколько яхт в самом большом яхт-клубе?",
            &club,
            &none
        ));
        assert!(!names_column("Какой яхт-клуб самый большой?", &club, &none));
        // "Bikes" are counted and name the rental; "fleet" only places them.
        club.en.entity = "bike rental".into();
        club.en.mul = "bikes in the fleet".into();
        assert!(names_column(
            "Which bike rental has the most bikes?",
            &club,
            &none
        ));
        assert!(!names_column(
            "Which bike rental has the largest fleet?",
            &club,
            &none
        ));
        assert!(!names_column(
            "Which of the bike rentals is the largest?",
            &club,
            &none
        ));
        let big = "Which bike rental has the biggest bikes in the fleet?";
        assert_eq!(sizes(big, &club), ["biggest"]);
        assert!(sizes("Which is the biggest bike rental by bikes?", &club).is_empty());
        for (q, word) in [
            ("Which winter garden is the largest?", "largest"),
            ("Какой зимний сад самый большой?", "большой"),
            ("How many in total?", "total"),
        ] {
            assert!(!names_column(q, &s, &HashSet::new()), "{q}");
            assert_eq!(pivot(q).unwrap(), word);
            assert!(names_column(q, &s, &HashSet::from([word])), "{q}");
        }
        for q in [
            "Total for plots under ten acres",
            "Highest output over 50 hectares",
            "Сколько суммарно для участков до десяти гектаров?",
            "Total except the last row",
            "Which farm is second by trees?",
            "Какая ферма третья по числу деревьев?",
            "Сколько деревьев на двух фермах?",
            "удали строки",
            "среднее количество",
            "Count where size > 1",
        ] {
            assert!(!supported(q));
        }
    }
}
