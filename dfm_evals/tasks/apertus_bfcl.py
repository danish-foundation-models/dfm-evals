"""BFCL categories with explicit empty descriptions for undocumented tools."""
from inspect_ai import task
from inspect_evals.bfcl.bfcl import bfcl


@task
def apertus_bfcl_category(categories: str, shuffle: bool = False):
    result = bfcl(categories=categories, shuffle=shuffle)
    for sample in result.dataset:
        for tool in sample.metadata['tools']:
            if tool.get('description') is None:
                tool['description'] = ''
    result.metadata = {**(result.metadata or {}),
                       'schema_adapter': 'Missing root tool descriptions are explicit empty strings',
                       'coverage': 'Pinned Inspect single-turn V1/V2 categories; V3 unsupported'}
    return result
