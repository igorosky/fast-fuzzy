#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct FuzzyHelper {
    cache: Vec<Vec<Option<usize>>>,
}

impl FuzzyHelper {
    #[inline]
    fn check_cache(&self, key: (usize, usize)) -> Option<usize> {
        self.cache
            .get(key.0)
            .and_then(|v| v.get(key.1))
            .and_then(|v| *v)
    }
    #[inline]
    fn insert_cache(&mut self, key: (usize, usize), value: usize) {
        if self.cache.len() <= key.0 {
            self.cache.resize(key.0 + 1, vec![]);
        }
        if self.cache[key.0].len() <= key.1 {
            self.cache[key.0].resize(key.1 + 1, None);
        }
        self.cache[key.0][key.1] = Some(value);
    }

    fn compare<C, Iter, Iter2>(
        &mut self,
        mut a: Iter,
        mut b: Iter2,
        a_pos: usize,
        b_pos: usize,
    ) -> usize
    where
        C: Eq,
        Iter: Iterator<Item = C> + Clone,
        Iter2: Iterator<Item = C> + Clone,
    {
        let key = (a_pos, b_pos);
        if let Some(result) = self.check_cache(key) {
            return result;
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
        }
        let result = match (a_val_opt, b_val_opt) {
            (Some(a_val), Some(b_val)) if a_val == b_val => unreachable!(),
            (Some(_), Some(_)) => {
                let a_skip = self.compare(a.clone(), b_cpy, a_pos + 1, b_pos);
                let b_skip = self.compare(a_cpy, b.clone(), a_pos, b_pos + 1);
                let replace = self.compare(a, b, a_pos + 1, b_pos + 1);
                a_skip.min(b_skip.min(replace)) + 1
            }
            (None, Some(_)) => 1 + b.count(),
            (Some(_), None) => 1 + a.count(),
            (None, None) => 0,
        };
        self.insert_cache(key, result);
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
    Str2: IntoIterator<IntoIter = StrIter2>,
    StrIter: Iterator<Item = Char> + Clone,
    StrIter2: Iterator<Item = Char> + Clone,
    Char: Eq,
{
    data.map(IntoStr::into).map(move |v| {
        FuzzyHelper::default().compare(search.clone().into_iter(), v.into_iter(), 0, 0)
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
    &'a Str: IntoIterator<IntoIter = StrIter> + Send + Sync,
    &'a Str2: IntoIterator<IntoIter = StrIter2>,
    StrIter: Iterator<Item = Char> + Clone,
    StrIter2: Iterator<Item = Char> + Clone,
    Char: Eq,
{
    use rayon::iter::ParallelIterator;
    use rayon::slice::ParallelSlice;
    data.par_chunks(chunk_size).flat_map_iter(|v| {
        v.into_iter()
            .map(|v| FuzzyHelper::default().compare(search.into_iter(), v.into().into_iter(), 0, 0))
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
    data.par_chunks(chunk_size).flat_map_iter(|v| {
        v.into_iter()
            .map(|v| FuzzyHelper::default().compare(search.chars(), v.as_ref().chars(), 0, 0))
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

    #[cfg(feature = "rayon")]
    #[test]
    fn basic_test_par() {
        use rayon::iter::ParallelIterator;

        use crate::fuzzy_search_par;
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
}
