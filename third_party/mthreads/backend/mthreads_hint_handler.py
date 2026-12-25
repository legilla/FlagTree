# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""MThreads ``# @hint:`` handler for safe opt-in per-kernel compiler attrs."""

import functools
import tokenize
from io import StringIO

from triton._C.libtriton import ir
from triton.compiler.hint_manager import BaseHintHandler

_BOOL_MODULE_HINTS = {
    "fast_exp2": "musa.fast_exp2",
    "reduce_bst": "musa.reduce_bst",
    "canonicalize_convert_elemwise": "musa.canonicalize_convert_elemwise",
    "tma_auto_group": "musa_tle.tma_auto_group",
}

_GATED_OPTIONS = frozenset({"disable_mtgpu_licm"})


class MthreadsHintHandler(BaseHintHandler):

    @staticmethod
    def get_node_hints(code_generator, node):
        line_flagtree_hints = getattr(code_generator, "flagtree_line_hints", {})
        return line_flagtree_hints.get(node.lineno)

    @staticmethod
    def maps_line_numbers_to_comment_hints(jit_fn):
        return dict(MthreadsHintHandler._maps_line_numbers_to_comment_hints_from_source(jit_fn.src))

    @staticmethod
    @functools.lru_cache(maxsize=256)
    def _maps_line_numbers_to_comment_hints_from_source(code_str):
        line_flagtree_hints = {}
        try:
            tokens = tokenize.generate_tokens(StringIO(code_str).readline)
            for tok_type, tok_text, start, _, _ in tokens:
                if tok_type == tokenize.COMMENT:
                    compact = tok_text.replace(" ", "").strip()
                    if compact.startswith("#@hint:"):
                        hint_val = compact[len("#@hint:"):].strip()
                        if hint_val:
                            line_flagtree_hints[start[0]] = hint_val
        except tokenize.TokenError:
            pass
        return line_flagtree_hints

    @staticmethod
    def attach_line_number_to_comment_mapping(tree, line_flagtree_hints):
        if tree.body:
            tree.body[0].line_flagtree_hints = line_flagtree_hints

    @staticmethod
    def _parse_tokens(line_flagtree_hints):
        tokens = []
        if not line_flagtree_hints:
            return tokens
        for raw in line_flagtree_hints.values():
            for part in raw.split(","):
                tok = part.strip()
                if tok:
                    tokens.append(tok)
        return tokens

    @staticmethod
    def apply_module_hints(module, line_flagtree_hints, context=None):
        tokens = MthreadsHintHandler._parse_tokens(line_flagtree_hints)
        if not tokens:
            return
        ctx = context if context is not None else module.context
        builder = ir.builder(ctx)
        for tok in tokens:
            if "=" in tok:
                key, value = tok.split("=", 1)
                key = key.strip()
                value = value.strip()
            else:
                key, value = tok, None

            if key in _GATED_OPTIONS:
                raise ValueError(f"# @hint: {key} is not supported; pass {key}=True together with "
                                 "reduce_bst=True via MUSAOptions")
            if key in _BOOL_MODULE_HINTS:
                if value is None or value.lower() in ("1", "true", "on"):
                    module.set_attr(_BOOL_MODULE_HINTS[key], builder.get_int32_attr(1))
                elif value.lower() in ("0", "false", "off"):
                    module.set_attr(_BOOL_MODULE_HINTS[key], builder.get_int32_attr(0))
                else:
                    raise ValueError(f"Invalid value for # @hint: {key}={value!r}")
            elif key == "exp2_vector_width":
                if value not in ("1", "2", "4"):
                    raise ValueError(f"# @hint: exp2_vector_width must be 1, 2, or 4, got {value!r}")
                module.set_attr("musa.exp2_vector_width", builder.get_int32_attr(int(value)))
            # Unrecognized tokens are ignored so cross-backend hints remain portable.
