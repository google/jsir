# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Public Python module for the `jsir` MLIR dialect."""

# Re-export generated operations and dialect symbols.
# pylint: disable=wildcard-import,unused-import
from ._jsir_ext import JsirBigIntLiteralAttr
from ._jsir_ext import JsirCommentBlockAttr
from ._jsir_ext import JsirCommentLineAttr
from ._jsir_ext import JsirForInOfKind
from ._jsir_ext import JsirIdentifierAttr
from ._jsir_ext import JsirImportAttributeAttr
from ._jsir_ext import JsirImportDefaultSpecifierAttr
from ._jsir_ext import JsirImportNamespaceSpecifierAttr
from ._jsir_ext import JsirImportSpecifierAttr
from ._jsir_ext import JsirInterpreterDirectiveAttr
from ._jsir_ext import JsirLocationAttr
from ._jsir_ext import JsirNullLiteralAttr
from ._jsir_ext import JsirNumericLiteralAttr
from ._jsir_ext import JsirPositionAttr
from ._jsir_ext import JsirPrivateNameAttr
from ._jsir_ext import JsirRegExpLiteralAttr
from ._jsir_ext import JsirStringLiteralAttr
from ._jsir_ext import JsirSymbolIdAttr
from ._jsir_ext import JsirTriviaAttr
from ._jsir_ext import register_dialects
from ._jsir_ops_ext_generated import *
from ._jsir_ops_gen import *
from ._jsir_ops_gen import _Dialect

# Unprefixed convenience aliases for attributes and enums:
PositionAttr = JsirPositionAttr
LocationAttr = JsirLocationAttr
CommentBlockAttr = JsirCommentBlockAttr
CommentLineAttr = JsirCommentLineAttr
SymbolIdAttr = JsirSymbolIdAttr
TriviaAttr = JsirTriviaAttr
InterpreterDirectiveAttr = JsirInterpreterDirectiveAttr
IdentifierAttr = JsirIdentifierAttr
PrivateNameAttr = JsirPrivateNameAttr
RegExpLiteralAttr = JsirRegExpLiteralAttr
NullLiteralAttr = JsirNullLiteralAttr
StringLiteralAttr = JsirStringLiteralAttr
NumericLiteralAttr = JsirNumericLiteralAttr
BigIntLiteralAttr = JsirBigIntLiteralAttr
ImportSpecifierAttr = JsirImportSpecifierAttr
ImportDefaultSpecifierAttr = JsirImportDefaultSpecifierAttr
ImportNamespaceSpecifierAttr = JsirImportNamespaceSpecifierAttr
ImportAttributeAttr = JsirImportAttributeAttr

ForInOfKind = JsirForInOfKind

# pylint: enable=wildcard-import,unused-import
