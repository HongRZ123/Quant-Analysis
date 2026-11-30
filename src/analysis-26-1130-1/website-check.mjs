import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

// Run the site's real attachment collector against the imported article.
const [website, vault, source, output, scratch] = process.argv.slice(2);
if (!scratch) throw Error('Expected: website-project vault article-file original-output scratch-directory');
const {reportAssetUrl} = await import(pathToFileURL(path.resolve(website,'scripts/report-assets.mjs')));
const article = path.resolve(vault, source);
const markdown = fs.readFileSync(article,'utf8');
const link = markdown.match(/\]\(([^()\n]*?Report\.html)(?:[?#][^)]*)?\)/i)?.[1];
if (!link) throw Error('Article has no report attachment');
const articleId = markdown.match(/^hongrz_id:\s*["']?([a-f\d-]{36})/mi)?.[1] || '00000000-0000-4000-8000-000000000000';
const files = new Map();
const href = reportAssetUrl(link,article,path.resolve(vault),files,articleId);
const prefix = href.slice('/media/'.length,href.lastIndexOf('/')+1);
const manifest = JSON.parse(fs.readFileSync(path.join(output,'tables/atlas_manifest.json'),'utf8'));
const expected = new Set(Object.keys(manifest));
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const bundle = path.resolve(scratch,'report');
for (const [name, bytes] of files) {
    assert(name.startsWith(prefix));
    const local = name.slice(prefix.length);
    const dest = path.resolve(bundle,local);
    assert(dest.startsWith(bundle+path.sep));
    fs.mkdirSync(path.dirname(dest),{recursive:true});
    fs.writeFileSync(dest,bytes);
    if (/^assets\/s\d{3}\.js$/.test(local)) {
        const key = path.basename(local);
        assert(expected.delete(key));
        assert.equal(bytes.length,manifest[key].bytes);
        assert.equal(sha(bytes),manifest[key].sha256);
    }
}
assert.equal(expected.size,0);
const html = fs.readFileSync(path.join(bundle,'Report.html'),'utf8');
const publicLinks = [...html.matchAll(/href="(https:\/\/github\.com\/HongRZ123\/Quant-Analysis\/blob\/[a-f\d]{40}\/[^"]+)"/g)].map(x=>x[1]);
for (const suffix of ['tables/daily.parquet','tables/cases.parquet','/README.md']) assert(publicLinks.some(x=>x.endsWith(suffix)),suffix);
assert(!html.includes('本地研究附件，未随文发布'));
const receipt = {files:files.size, charts:Object.keys(manifest).length, main_bytes:Buffer.byteLength(html),
    max_chart_bytes:Math.max(...Object.values(manifest).map(x=>x.bytes)), chart_bytes:Object.values(manifest).reduce((a,x)=>a+x.bytes,0),
    public_evidence_links:publicLinks, content_hash:href.split('/').at(-2)};
fs.writeFileSync(path.join(scratch,'package-check.json'),JSON.stringify(receipt,null,2));
console.log(JSON.stringify(receipt));
