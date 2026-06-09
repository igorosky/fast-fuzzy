#[derive(Debug, Clone, PartialEq, Eq)]
struct FuzzyHelper {
    cache: Box<[Option<usize>]>,
    best: Option<usize>,
    a_len: usize,
    b_len: usize,
}

impl FuzzyHelper {
    #[inline]
    fn new(a_len: usize, b_len: usize) -> Self {
        Self {
            cache: vec![None; (a_len + 1) * (b_len + 1)].into_boxed_slice(),
            best: None,
            a_len,
            b_len,
        }
    }

    fn compare<C, Iter, Iter2>(
        &mut self,
        mut a: Iter,
        mut b: Iter2,
        mut a_pos: usize,
        mut b_pos: usize,
        score: usize,
    ) -> Option<usize>
    where
        C: Eq,
        Iter: Iterator<Item = C> + Clone,
        Iter2: Iterator<Item = C> + Clone,
    {
        if self.best.is_some_and(|v| v < score) {
            return None;
        }
        let key = a_pos * (self.a_len + 1) + b_pos;
        if let Some(result) = self.cache[key] {
            let new_score = score + result;
            if self.best.map(|v| v > new_score).unwrap_or(true) {
                self.best = Some(new_score);
                return Some(result);
            }
            return None;
        }
        let mut a_cpy = a.clone();
        let mut b_cpy = b.clone();
        let mut a_val_opt = a.next();
        let mut b_val_opt = b.next();
        while a_val_opt.is_some() && a_val_opt == b_val_opt {
            a_cpy = a.clone();
            b_cpy = b.clone();
            a_val_opt = a.next();
            b_val_opt = b.next();
            a_pos += 1;
            b_pos += 1;
        }
        let result = match (a_val_opt, b_val_opt) {
            (Some(a_val), Some(b_val)) if a_val == b_val => unreachable!(),
            (Some(_), Some(_)) => {
                if self.best.is_some_and(|v| v == score) {
                    // Prune
                    return None;
                }
                let new_score = score + 1;
                let mut result =
                    self.compare(a.clone(), b.clone(), a_pos + 1, b_pos + 1, new_score);
                if let Some(b_skip) = self.compare(a_cpy, b, a_pos, b_pos + 1, new_score) {
                    result = Some(result.unwrap_or(b_skip).min(b_skip))
                }
                if let Some(a_skip) = self.compare(a, b_cpy, a_pos + 1, b_pos, new_score) {
                    result = Some(result.unwrap_or(a_skip).min(a_skip))
                }
                result.map(|v| v + 1)
            }
            (None, Some(_)) => Some(self.b_len - b_pos),
            (Some(_), None) => Some(self.a_len - a_pos),
            (None, None) => Some(0),
        };
        if let Some(result) = result {
            self.cache[key] = Some(result);
            let new_best = score + result;
            self.best = Some(self.best.map_or(new_best, |v| v.min(new_best)));
        }
        result
    }
}

pub fn fuzzy_search<Str, Str2, Char, IntoStrIter, IntoStr, StrIter, StrIter2>(
    search: Str,
    data: IntoStrIter,
) -> impl Iterator<Item = usize>
where
    IntoStrIter: Iterator<Item = IntoStr>,
    IntoStr: Into<Str2>,
    Str: IntoIterator<IntoIter = StrIter> + Clone,
    Str2: IntoIterator<IntoIter = StrIter2> + Clone,
    StrIter: Iterator<Item = Char> + Clone,
    StrIter2: Iterator<Item = Char> + Clone,
    Char: Eq,
{
    let search_len = search.clone().into_iter().count();
    data.map(IntoStr::into).map(move |v| {
        FuzzyHelper::new(search_len, v.clone().into_iter().count())
            .compare(search.clone().into_iter(), v.into_iter(), 0, 0, 0)
            .expect("Internal error - lack of any distance?")
    })
}

#[inline]
pub fn fuzzy_search_str<'a, IntoStrIter>(
    search: &str,
    data: IntoStrIter,
) -> impl Iterator<Item = usize>
where
    IntoStrIter: Iterator<Item = &'a str>,
{
    use std::str::Chars;
    fuzzy_search::<Chars, Chars, char, _, _, _, _>(search.chars(), data.map(|v| v.chars()))
}

#[cfg(feature = "rayon")]
pub fn fuzzy_search_par<'a, Str, Str2: 'a, Char, IntoStr, StrIter, StrIter2>(
    search: &'a Str,
    data: &'a [IntoStr],
    chunk_size: usize,
) -> impl rayon::iter::ParallelIterator<Item = usize> + 'a
where
    IntoStr: Sync,
    &'a IntoStr: Into<&'a Str2>,
    Str: Sync,
    &'a Str: IntoIterator<IntoIter = StrIter>,
    &'a Str2: IntoIterator<IntoIter = StrIter2>,
    StrIter: Iterator<Item = Char> + Clone,
    StrIter2: Iterator<Item = Char> + Clone,
    Char: Eq,
{
    use rayon::iter::ParallelIterator;
    use rayon::slice::ParallelSlice;
    let search_len = search.into_iter().count();
    data.par_chunks(chunk_size).flat_map_iter(move |v| {
        v.into_iter().map(move |v| {
            FuzzyHelper::new(search_len, v.into().into_iter().count())
                .compare(search.into_iter(), v.into().into_iter(), 0, 0, 0)
                .expect("Internal error - lack of any distance?")
        })
    })
}

#[cfg(feature = "rayon")]
#[inline]
pub fn fuzzy_search_par_str<'a, IntoStr: AsRef<str> + Sync>(
    search: &'a str,
    data: &'a [IntoStr],
    chunk_size: usize,
) -> impl rayon::iter::ParallelIterator<Item = usize> + 'a {
    use rayon::iter::ParallelIterator;
    use rayon::slice::ParallelSlice;
    let search_len = search.chars().count();
    data.par_chunks(chunk_size).flat_map_iter(move |v| {
        v.into_iter().map(move |v| {
            FuzzyHelper::new(search_len, v.as_ref().chars().count())
                .compare(search.chars(), v.as_ref().chars(), 0, 0, 0)
                .expect("Internal error - lack of any distance?")
        })
    })
}

#[cfg(test)]
mod test {
    use crate::fuzzy_search_str;

    #[test]
    fn basic_test() {
        let result = fuzzy_search_str(
            "abc",
            vec!["abc", "abdcc", "aabbcc", "abecadło"].into_iter(),
        )
        .collect::<Vec<_>>();
        assert_eq!(result, vec![0, 2, 3, 5]);
    }

    #[test]
    fn edge_cases() {
        let result = fuzzy_search_str("", vec!["abc", ""].into_iter()).collect::<Vec<_>>();
        assert_eq!(result, vec![3, 0]);

        let result = fuzzy_search_str("abc", vec!["abc", ""].into_iter()).collect::<Vec<_>>();
        assert_eq!(result, vec![0, 3]);

        let result = fuzzy_search_str("abc", vec![].into_iter()).collect::<Vec<_>>();
        assert_eq!(result, vec![]);

        let result = fuzzy_search_str("", vec![].into_iter()).collect::<Vec<_>>();
        assert_eq!(result, vec![]);
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn basic_test_par() {
        use crate::fuzzy_search_par;
        use rayon::iter::ParallelIterator;

        let mut result = fuzzy_search_par::<'_, _, _, _, _, _, _>(
            &vec![1, 2, 3],
            vec![
                vec![1, 2, 3],
                vec![1, 2, 4, 3, 3],
                vec![1, 1, 2, 2, 3, 3],
                vec![1, 2, 5, 3, 1, 4, 13, 16],
            ]
            .as_slice(),
            10000,
        )
        .collect::<Vec<_>>();
        result.sort();
        let mut expected = vec![0, 2, 3, 5];
        expected.sort();
        assert_eq!(result, expected);
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn basic_test_par_str() {
        use rayon::iter::ParallelIterator;

        use crate::fuzzy_search_par_str;
        let mut result = fuzzy_search_par_str(
            "abc",
            vec!["abc", "abdcc", "aabbcc", "abecadło"].as_slice(),
            10000,
        )
        .collect::<Vec<_>>();
        result.sort();
        let mut expected = vec![0, 2, 3, 5];
        expected.sort();
        assert_eq!(result, expected);
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn performance_test_par() {
        use rayon::iter::ParallelIterator;
        const SIZE: usize = 100000000;

        use crate::fuzzy_search_par_str;
        let data = vec!["abc", "abdcc", "aabbcc", "abecadło"]
            .into_iter()
            .cycle()
            .take(SIZE)
            .collect::<Vec<_>>();
        let start = std::time::Instant::now();
        let mut result = fuzzy_search_par_str("abc", data.as_slice(), 100000).collect::<Vec<_>>();
        let end = std::time::Instant::now();
        result.sort();
        let mut expected = vec![0, 2, 3, 5]
            .into_iter()
            .cycle()
            .take(SIZE)
            .collect::<Vec<_>>();
        expected.sort();
        assert_eq!(result, expected);
        println!("Duration: {:#?}", end - start);
    }
}
