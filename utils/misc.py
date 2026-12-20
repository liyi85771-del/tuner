# Copyright (c) 2022 Huawei Technologies Co.,Ltd.
#
# openGauss is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import configparser
import json
import os
import pickle
import re
import numpy as np
from scipy.linalg import block_diag

BLANK = " "
RED_FMT = "\033[31;1m{}\033[0m"
GREEN_FMT = "\033[32;1m{}\033[0m"
YELLOW_FMT = "\033[33;1m{}\033[0m"
WHITE_FMT = "\033[37;1m{}\033[0m"

config = None


class cached_property:
    """
    A decorator for caching properties in classes.
    """

    def __init__(self, func):
        self.func = func

    def __get__(self, instance, owner):
        if instance is None:
            return self

        val = self.func(instance)
        setattr(owner, self.func.__name__, val)
        return val


def to_tuples(text):
    """Parse execution result by using gsql
    and convert to tuples."""
    lines = text.splitlines()
    separator_location = -1
    for i, line in enumerate(lines):
        # Find separator line such as '-----+-----+------'.
        if re.match(r"^\s*?[-|+]+\s*$", line):
            separator_location = i
            break

    if separator_location < 0:
        return []

    separator = lines[separator_location]
    left = 0
    right = len(separator)
    locations = list()
    while left < right:
        try:
            location = separator.index("+", left, right)
        except ValueError:
            break
        locations.append(location)
        left = location + 1
    # Record each value start location and end location.
    pairs = list(zip([0] + locations, locations + [right]))
    tuples = []
    row = []
    wrap_flag = False
    # Continue to parse each line.
    for line in lines[separator_location + 1 :]:
        # Prevent from parsing bottom lines.
        if len(line.strip()) == 0 or re.match(r"\(\d+ rows?\)", line):
            continue
        # Parse a record to tuple.
        if wrap_flag:
            row[-1] += line[pairs[-1][0] + 1 : pairs[-1][1]].strip()
        else:
            for start, end in pairs:
                # Increase 1 to start index to go over vertical bar (|).
                row.append(line[start + 1 : end].strip())

        if len(line) == right and re.match(r".*\s*\+$", line):
            wrap_flag = True
            row[-1] = row[-1].strip("+").strip(BLANK) + BLANK
        else:
            tuples.append(tuple(row))
            row = []
            wrap_flag = False
    return tuples


def clip(val, lower, upper):
    """
    Given an interval, the value outside the interval is clipped to the interval edges.
    :param val: The value to clip.
    :param lower: Minimum value.
    :param upper: Maximum value.
    :return: Clipped value.
    """
    val = max(lower, val, key=lambda x: float(x))
    val = min(upper, val, key=lambda x: float(x))
    return val


def construct_dividing_line(title="", padding="-"):
    """
    Return a dividing line.
    """
    try:
        term_width = os.get_terminal_size().columns
    except OSError:
        term_width = 120

    side_width = max(0, (term_width - len(title)) // 2 - 1)

    if title == "":
        return padding * term_width
    else:
        return padding * side_width + " " + title + " " + padding * side_width


def batch_block_diag(a, b):
    """
    This does what scipy.linalg.block_diag does but in batch mode and with only 2 array
    https://docs.scipy.org/doc/scipy-0.14.0/reference/generated/scipy.linalg.block_diag.html
    """
    a_shape = a.shape
    b_shape = b.shape

    if len(a_shape) == 2:
        return block_diag(a, b)

    assert len(a_shape) == 3
    assert len(b_shape) == 3

    assert a_shape[0] == b_shape[0]  # the batch dimension

    res = np.zeros((a_shape[0], a_shape[1] + b_shape[1], a_shape[2] + b_shape[2]))
    res[:, : a_shape[1], : a_shape[2]] = a
    res[:, a_shape[1] :, a_shape[2] :] = b

    return res


def batch_block_diag_many(*arrs):
    shapes = np.array([a.shape for a in arrs], dtype=np.int64)

    if len(shapes[0]) == 2:
        return block_diag(*arrs)

    # shapes is now 2D: num_arrs x 3

    res = np.zeros((shapes[0][0], shapes[:, 1].sum(), shapes[:, 2].sum()))

    r, c = 0, 0
    for i, (batch, rr, cc) in enumerate(shapes):
        res[:, r : r + rr, c : c + cc] = arrs[i]
        r += rr
        c += cc

    return res


class AttrDict(dict):
    """
    Behaves like a dictionary but additionally has attribute-style access
    for both read and write.
    e.g. x["key"] and x.key are the same,
    e.g. can iterate using:  for k, v in x.items().
    Can sublcass for specific data classes; must call AttrDict's __init__().
    """

    def __init__(self, *args, **kwargs):
        dict.__init__(self, *args, **kwargs)
        self.__dict__ = self

    def copy(self):
        """
        Provides a "deep" copy of all unbroken chains of types AttrDict, but
        shallow copies otherwise, (e.g. numpy arrays are NOT copied).
        """
        return type(self)(
            **{k: v.copy() if isinstance(v, AttrDict) else v for k, v in self.items()}
        )


def convert_to_number(value):
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def get_config(filepath):
    cp = configparser.ConfigParser(inline_comment_prefixes=("#", ";", "'"))
    cp.read(filepath)
    config = {}

    for section in cp.sections():
        config.update(cp[section])

    _config = {k: convert_to_number(v) for k, v in config.items()}

    return _config


def json_file_to_dict(filepath):
    with open(filepath, "r") as file:
        dict = json.load(file)
    return dict


def get_knobs_name(file_path):
    with open(file_path, "r") as file:
        config_dict = json.load(file)
    return list(config_dict.keys())


def save_state_actions(state_action, filename):

    f = open(filename, "wb")
    pickle.dump(state_action, f)
    f.close()
