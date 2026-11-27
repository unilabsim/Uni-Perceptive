"""String matching utilities, copied verbatim from mjlab.

Source: mjlab ``utils/lab_api/string.py`` (BSD-3-Clause). Only
``resolve_matching_names`` and its internal helpers are included; see NOTICE.
"""

from __future__ import annotations

import re

__all__ = [
    "resolve_matching_names",
]


def resolve_matching_names(keys: str | Sequence[str], list_of_strings: Sequence[str], preserve_order: bool=False) -> tuple[list[int], list[str]]:
    """Match a list of query regular expressions against a list of strings and return the matched indices and names.

    When a list of query regular expressions is provided, the function checks each target string against each
    query regular expression and returns the indices of the matched strings and the matched strings.

    If the :attr:`preserve_order` is True, the ordering of the matched indices and names follows the order
    of the query regular expressions. This means that the ordering is dictated by the order of the query keys
    and not the order of the target strings.

    If the :attr:`preserve_order` is False, the ordering of the matched indices and names follows the order
    of the target strings (i.e., the order in which they appear in :attr:`list_of_strings`).

    For example, consider the list of strings is ['a', 'b', 'c', 'd', 'e'] and the regular expressions are ['a|c', 'b'].
    If :attr:`preserve_order` is False, then the function will return the indices of the matched strings and the
    strings as: ([0, 1, 2], ['a', 'b', 'c']). When :attr:`preserve_order` is True, it will return them as:
    ([0, 2, 1], ['a', 'c', 'b']).

    Note:
        The function does not sort the indices. It returns the indices in the order they are found.

    Args:
        keys: A regular expression or a list of regular expressions to match the strings in the list.
        list_of_strings: A list of strings to match.
        preserve_order: Whether to preserve the order of the query keys in the returned values. Defaults to False.

    Returns:
        A tuple of lists containing the matched indices and names.

    Raises:
        ValueError: When multiple matches are found for a string in the list.
        ValueError: When not all regular expressions are matched.
    """
    if isinstance(keys, str):
        keys = [keys]
    index_list = []
    names_list = []
    key_idx_list = []
    target_strings_match_found = [None for _ in range(len(list_of_strings))]
    keys_match_found = [[] for _ in range(len(keys))]
    for (target_index, potential_match_string) in enumerate(list_of_strings):
        for (key_index, re_key) in enumerate(keys):
            if re.fullmatch(re_key, potential_match_string):
                if target_strings_match_found[target_index]:
                    raise ValueError(f"Multiple matches for '{potential_match_string}': '{target_strings_match_found[target_index]}' and '{re_key}'!")
                target_strings_match_found[target_index] = re_key
                index_list.append(target_index)
                names_list.append(potential_match_string)
                key_idx_list.append(key_index)
                keys_match_found[key_index].append(potential_match_string)
    if preserve_order:
        reordered_index_list = [None] * len(index_list)
        global_index = 0
        for key_index in range(len(keys)):
            for (key_idx_position, key_idx_entry) in enumerate(key_idx_list):
                if key_idx_entry == key_index:
                    reordered_index_list[key_idx_position] = global_index
                    global_index += 1
        index_list_reorder = [None] * len(index_list)
        names_list_reorder = [None] * len(index_list)
        for (idx, reorder_idx) in enumerate(reordered_index_list):
            index_list_reorder[reorder_idx] = index_list[idx]
            names_list_reorder[reorder_idx] = names_list[idx]
        index_list = index_list_reorder
        names_list = names_list_reorder
    if not all(keys_match_found):
        msg = '\n'
        for (key, value) in zip(keys, keys_match_found):
            msg += f'\t{key}: {value}\n'
        msg += f'Available strings: {list_of_strings}\n'
        raise ValueError(f'Not all regular expressions are matched! Please check that the regular expressions are correct: {msg}')
    return (index_list, names_list)
