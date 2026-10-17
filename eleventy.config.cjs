module.exports = function (config) {
  config.addPassthroughCopy({ 'index.html': 'index.html', 'site/assets': 'assets' });
  config.addPreprocessor('publication', 'md', (data) => {
    if (process.env.BLOG_DRAFTS === '1') return;
    if (data.draft || (data.date && new Date(data.date) > new Date())) return false;
  });
  config.addCollection('posts', api => api.getFilteredByTag('post').sort((a,b) => b.date-a.date));
  config.addFilter('blogCards', (posts, external) => [
    ...posts.map(post => ({...post.data, date:post.date, url:post.url, external:false})),
    ...external.map(post => ({...post, external:true}))
  ].sort((a,b) => new Date(b.date)-new Date(a.date)));
  config.addFilter('readableDate', date => new Intl.DateTimeFormat('en-GB', {day:'numeric',month:'long',year:'numeric',timeZone:'UTC'}).format(new Date(date)));
  config.addFilter('isoDate', date => new Date(date).toISOString().slice(0,10));
  config.addFilter('readingTime', content => Math.max(1, Math.ceil(content.replace(/<[^>]*>/g,' ').split(/\s+/).length / 220)));
  return {dir:{input:'site',output:'_site'},markdownTemplateEngine:'njk',htmlTemplateEngine:'njk'};
};
