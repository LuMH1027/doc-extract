from merge_blocks_and_spans import (
    fill_spans_in_blocks,
    fix_block_spans,
    merge_para_with_text
)


def order_blocks(blocks):
    def calculate_oder(poly):
        xmin, ymin, _, _, xmax, ymax, _, _ = poly
        return ymin * 3000 + xmin
    return sorted(blocks, key=lambda item: calculate_oder(item['poly']))


def convert2md(extract_res):
    blocks = []
    spans = []

    for item in extract_res['layout_dets']:
        if item['category_type'] in ['inline', 'text', 'isolated']:
            text_key = 'text' if item['category_type'] == 'text' else 'latex'
            xmin, ymin, _, _, xmax, ymax, _, _ = item['poly']
            spans.append(
                {
                    "type": item['category_type'],
                    "bbox": [xmin, ymin, xmax, ymax],
                    "content": item[text_key]
                }
            )
            if item['category_type'] == "isolated":
                item['category_type'] = "isolate_formula"
                blocks.append(item)
        else:
            blocks.append(item)

    blocks_types = ["title", "plain text", "figure_caption", "table_caption",
                    "table_footnote", "isolate_formula", "formula_caption"]

    need_fix_bbox = []
    final_block = []
    for block in blocks:
        block_type = block["category_type"]
        if block_type in blocks_types:
            need_fix_bbox.append(block)
        else:
            final_block.append(block)

    block_with_spans, spans = fill_spans_in_blocks(
        need_fix_bbox, spans, 0.6)
    fix_blocks = fix_block_spans(block_with_spans)
    for para_block in fix_blocks:
        result = merge_para_with_text(para_block)
        if para_block['type'] == "isolate_formula":
            para_block['saved_info']['latex'] = result
        else:
            para_block['saved_info']['text'] = result
        final_block.append(para_block['saved_info'])

    final_block = order_blocks(final_block)
    md_text = ""
    for block in final_block:
        if block['category_type'] == "title":
            md_text += "\n# " + block['text'] + "\n"
        elif block['category_type'] in ["isolate_formula"]:
            md_text += "\n" + block['latex'] + "\n"
        elif block['category_type'] in ["plain text", "figure_caption", "table_caption"]:
            md_text += " " + block['text'] + " "
        elif block['category_type'] in ["figure", "table"]:
            continue
        else:
            continue
    return md_text


if __name__ == "__main__":
    import json
    with open('output\page_res.json', 'r', encoding='utf-8') as file:
        data = json.load(file)
    print(convert2md(data[0]))
    with open('output\page_res.md', 'w', encoding='utf-8') as file:
        file.write(convert2md(data[0]))
