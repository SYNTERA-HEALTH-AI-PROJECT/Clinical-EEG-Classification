#!/usr/bin/env python3
"""Non-destructive, approximate LaTeX source audit; not a full reference check.
Accept a folder with main.tex and .bib or a ZIP (possibly nested Overleaf ZIP).
"""
import argparse,zipfile,io,re,json
from pathlib import Path

def read_sources(p):
    if p.is_dir():
        return {str(x.relative_to(p)):x.read_text(encoding='utf8',errors='replace') for x in p.rglob('*') if x.suffix.lower() in ('.tex','.bib')}
    if p.suffix.lower()=='.zip':
        with zipfile.ZipFile(p) as z:
            source={x:z.read(x).decode('utf8','replace') for x in z.namelist() if x.endswith(('.tex','.bib'))}
            if source:return source
            nested=[x for x in z.namelist() if x.lower().endswith('.zip')]
            if len(nested)==1:
                with zipfile.ZipFile(io.BytesIO(z.read(nested[0]))) as q:
                    return {x:q.read(x).decode('utf8','replace') for x in q.namelist() if x.endswith(('.tex','.bib'))}
    raise ValueError(f'No readable .tex/.bib in {p}')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args(); src=read_sources(a.source)
    tex='\n'.join(v for k,v in src.items() if k.endswith('.tex'))
    bib='\n'.join(v for k,v in src.items() if k.endswith('.bib'))
    cites=set()
    for key in re.findall(r'\\(?:cite[a-zA-Z*]*|nocite)\s*(?:\[[^\]]*\])*\{([^{}]+)\}',tex):
        cites.update(x.strip() for x in key.split(',') if x.strip())
    bibkeys=set(re.findall(r'@\w+\s*\{\s*([^,\s]+)\s*,',bib))
    tmp=re.sub(r'(?m)(?<!\\)%[^\n]*','',tex)
    for env in ('figure','table','figure*','table*','algorithm'):
        tmp=re.sub(r'\\begin\{'+re.escape(env)+r'\}.*?\\end\{'+re.escape(env)+r'\}',' ',tmp,flags=re.S)
    tmp=re.sub(r'\\(?:cite|ref|label|url|href|begin|end|includegraphics|input)[a-zA-Z*]*(?:\[[^\]]*\])?\{[^{}]*\}',' ',tmp)
    tmp=re.sub(r'\\[a-zA-Z*]+(?:\[[^\]]*\])?',' ',tmp)
    tmp=re.sub(r'\$[^$]*\$',' ',tmp)
    tmp=re.sub(r'[{}\\]',' ',tmp)
    words=re.findall(r'\b[\w-]+\b',tmp)
    needles=['CITATION NEEDED','[TK]','TODO','PLACEHOLDER','Phase-1','Phase-16','Phase-17','aligned runs']
    result={'source':str(a.source),'tex_files':len([x for x in src if x.endswith('.tex')]),
            'bib_files':len([x for x in src if x.endswith('.bib')]),
            'approximate_source_word_count_NOT_submission_verified':len(words),
            'cited_keys':len(cites),'bibliography_keys':len(bibkeys),
            'missing_bib_keys':sorted(cites-bibkeys),
            'patterns_found':{n:len(re.findall(re.escape(n),tex,re.I)) for n in needles},
            'cautions':['Word count is rough; verify with journal guidance or texcount.',
                        'Existence of a BibTeX key does not verify authors, year, journal, DOI or publication status.',
                        'This audit only inspects the supplied manuscript snapshot, not an online current Overleaf project.']}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
