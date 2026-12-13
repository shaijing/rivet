"""Read-only Rust operation catalogue. Aliases resolve to canonical OpKind values."""

from .autograd import AttrSchema, OpKind, OpSchema, OpSignature

get = OpKind
list = OpKind.query

__all__ = ["AttrSchema", "OpKind", "OpSchema", "OpSignature", "get", "list"]
