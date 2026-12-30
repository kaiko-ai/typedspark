from typing import Annotated

from pyspark.sql.types import IntegerType, StringType

from typedspark import Column, ColumnMeta, DayTimeIntervalType, IntervalType, Schema
from typedspark._schema.get_schema_definition import _replace_literal, _replace_literals


class A(Schema):
    """This is a docstring for A."""

    a: Annotated[Column[IntegerType], "Some column"]
    b: Column[StringType]


def test_replace_literal():
    result = _replace_literal(
        "DayTimeIntervalType[Literal[0], Literal[1]]",
        replace_literals_in=DayTimeIntervalType,
        original="Literal[0]",
        replacement="IntervalType.DAY",
    )
    expected = "DayTimeIntervalType[IntervalType.DAY, Literal[1]]"

    assert result == expected


def test_replace_literals():
    result = _replace_literals(
        "DayTimeIntervalType[Literal[0], Literal[1]]",
        replace_literals_in=DayTimeIntervalType,
        replace_literals_by=IntervalType,
    )
    expected = "DayTimeIntervalType[IntervalType.DAY, IntervalType.HOUR]"

    assert result == expected


def test_get_schema_definition_as_string():
    result = A.get_schema_definition_as_string(include_documentation=True)
    expected = '''from typing import Annotated

from pyspark.sql.types import IntegerType, StringType

from typedspark import Column, ColumnMeta, Schema


class A(Schema):
    """This is a docstring for A."""

    a: Annotated[Column[IntegerType], ColumnMeta(comment="Some column")]
    b: Annotated[Column[StringType], ColumnMeta(comment="")]
'''
    assert result == expected


class B(Schema):
    """This is a docstring for B."""

    a: Annotated[Column[IntegerType], ColumnMeta(comment="Some column")]
    b: Annotated[Column[StringType], ColumnMeta(comment="The customer's name")]
    c: Annotated[Column[StringType], ColumnMeta(comment='An "x" or \\ or typing.y\nor é')]
    d: Annotated[Column[StringType], "It's a plain string"]
    e: Annotated[Column[StringType], ColumnMeta()]


def test_get_schema_definition_as_string_with_column_meta():
    result = B.get_schema_definition_as_string(include_documentation=True)
    expected = '''from typing import Annotated

from pyspark.sql.types import IntegerType, StringType

from typedspark import Column, ColumnMeta, Schema


class B(Schema):
    """This is a docstring for B."""

    a: Annotated[Column[IntegerType], ColumnMeta(comment="Some column")]
    b: Annotated[Column[StringType], ColumnMeta(comment="The customer's name")]
    c: Annotated[Column[StringType], ColumnMeta(comment="An \\"x\\" or \\\\ or typing.y\\nor é")]
    d: Annotated[Column[StringType], ColumnMeta(comment="It's a plain string")]
    e: Annotated[Column[StringType], ColumnMeta(comment="")]
'''
    assert result == expected

    namespace: dict = {}
    exec(result, namespace)
    generated = namespace["B"].get_metadata()
    assert {name: generated[name] for name in "abc"} == {
        name: B.get_metadata()[name] for name in "abc"
    }


def test_get_schema_definition_as_string_without_documentation():
    result = B.get_schema_definition_as_string()
    expected = """from pyspark.sql.types import IntegerType, StringType

from typedspark import Column, Schema


class B(Schema):
    a: Column[IntegerType]
    b: Column[StringType]
    c: Column[StringType]
    d: Column[StringType]
    e: Column[StringType]
"""
    assert result == expected
