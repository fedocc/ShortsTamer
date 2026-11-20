"""Apply reviewed episode-unit metadata; no retrieval, scoring or text modification."""
from copy import deepcopy


def group_id(review):
    slugs = {'tt1752584': 'classy-christmas', 'tt1848620': 'search-committee'}
    if review['media_id'] not in slugs:
        raise ValueError('Episode group has not been curated')
    slug = slugs[review['media_id']]
    return f"episode-group:{review['series_imdb_id']}:{slug}"


def annotate_subtitle(record, reviews):
    """The correction is bound to one selected source file, never an IMDb-wide rename."""
    for review in reviews:
        if (record.get('media_id'), record.get('source_path'), str(record.get('subtitle_variant_id'))) != (
                review['media_id'], review['source_path'], str(review['subtitle_variant_id'])):
            continue
        result = deepcopy(record)
        result['episode_unit_review_id'] = review['case_id']
        result['unit_scope'] = review['selected_source_coverage']
        result['part_boundary_ms'] = None
        result['unit_target_id'] = review['media_id']
        result['eligible_for_exact_part_supervision'] = review['selected_source_coverage'] == 'single_part'
        result['eligible_for_exact_episode_supervision'] = review.get('eligible_for_exact_episode_supervision', not review['requires_group_target'])
        if review['requires_group_target']:
            result['unit_target_id'] = group_id(review)
            result['unit_scope'] = 'combined_episode_group'
        if review.get('correction'):
            provenance_fields = {'media_id', 'title', 'season', 'episode'} | set(review['correction'])
            result['source_identity_metadata'] = {k: record[k] for k in sorted(provenance_fields) if k in record}
            for field, value in review['correction'].items():
                if field == 'media_id' or field in record: result[field] = value
            result['unit_target_id'] = review['correction']['media_id']
            result['source_declared_unit_scope'] = result['unit_scope']
            result['unit_scope'] = review.get('corrected_unit_scope', 'full_episode')
            result['identity_status'] = 'corrected_from_source_content'
        else:
            result['identity_status'] = 'unit_reviewed'
        return result
    return deepcopy(record)


def annotate_plot(record, reviews):
    """A whole synopsis under a part's legacy ID becomes group-only, never another story."""
    result = deepcopy(record)
    for review in reviews:
        if review.get('applies_to') == 'subtitle_source_only': continue
        if record['media_id'] != review['media_id']: continue
        result['episode_unit_review_id'] = review['case_id']
        result['eligible_for_exact_part_supervision'] = False
        result['eligible_for_exact_episode_supervision'] = True
        if review['media_id'] in ('tt1752584', 'tt1848620'):
            result['source_scope_metadata'] = {'scope': record['scope'], 'media_id': record['media_id']}
            result['scope'] = 'episode_group'
            result['unit_target_id'] = group_id(review)
            result['eligible_for_exact_part_supervision'] = False
            result['eligible_for_exact_episode_supervision'] = False
            result['unit_component_source_ids'] = review['plot_group_component_ids']
            result['part_boundary_ms'] = None
        else:
            result['unit_target_id'] = record['media_id']
            result['unit_scope'] = review['catalog_unit_kind']
        break
    return result


def context_coverage(review, source_episode_ids):
    """Classify coverage of supplied source descriptors without inventing cut points."""
    supplied, required = set(source_episode_ids), set(review['component_ids'])
    if not supplied or not supplied <= required: return 'no_verified_relation'
    if supplied != required: return 'partial_context'
    if review['requires_group_target']: return 'whole_group_context_only'
    if review.get('tvmaze_alternate_list_id'): return 'whole_story_edition_alignment_unverified'
    return 'whole_unit_context'
