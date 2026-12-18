//! Conservative checks for the supported operation set. These are vetoes,
//! not an alternate op/column classifier. A method must still pass FCD,
//! project scoping, schema and tool checks. Not a security boundary.
use crate::field::{Labels, Schema};

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .replace('ё', "е")
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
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
        .any(|w| w.chars().any(char::is_numeric) && w != "1")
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
                | "if"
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
                | "если"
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
/// one <entity>" vs "units per <group>". Do not silently swap columns.
pub(crate) fn compatible(q: &str, schema: &Schema, role: &str) -> bool {
    let query = tokens(q);
    let terms = words(q);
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
        assert!(!compatible("How many trees in the winter garden?", &s, "b"));
        assert!(!compatible("Сколько всего плодов?", &s, "a"));
        assert!(compatible("How many fruits per tree?", &s, "b"));
        // One group is a rate, one entity is a total.
        assert!(compatible("Most fruits in one tree?", &s, "b"));
        assert!(compatible(
            "Сколько максимум плодов на одном дереве?",
            &s,
            "b"
        ));
        assert!(!compatible("Most fruits in one winter garden?", &s, "b"));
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
        for q in [
            "Total for plots under ten acres",
            "Highest output over 50 hectares",
            "Сколько суммарно для участков до десяти гектаров?",
            "Total except the last row",
            "How many if it rains?",
            "удали строки",
            "среднее количество",
            "Count where size > 1",
        ] {
            assert!(!supported(q));
        }
    }
}
