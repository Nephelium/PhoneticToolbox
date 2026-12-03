import MarkdownIt from 'markdown-it';

const SAFE_LINK_RE=/^https?:\/\//i;

const md=new MarkdownIt({
  html:false,
  linkify:true,
  breaks:true,
  typographer:false,
});

md.disable('image');

const defaultValidateLink=md.validateLink.bind(md);
md.validateLink=(url:string)=>SAFE_LINK_RE.test(url.trim())&&defaultValidateLink(url);

const defaultLinkOpen=md.renderer.rules.link_open||((tokens,idx,options, _env,self)=>self.renderToken(tokens,idx,options));
md.renderer.rules.link_open=(tokens,idx,options,env,self)=>{
  const token=tokens[idx];
  token?.attrSet('target','_blank');
  token?.attrSet('rel','noopener noreferrer');
  return defaultLinkOpen(tokens,idx,options,env,self);
};

export function renderAiMarkdown(source:string):string {
  return md.render(String(source||''));
}
