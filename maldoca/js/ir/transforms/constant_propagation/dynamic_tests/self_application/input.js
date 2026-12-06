// Self-application threads a cycle through a parameter binding, which the
// SCC cycle guard in GetConstBindings() cannot see. The analysis must not
// recurse without bound; it gives up and leaves the call unfolded.
function g(h) {
  return h(h);
}
g(g);
// Shallow inline calls must still fold.
function id(x) {
  return x;
}
function add(a, b) {
  return a + b;
}
var r = add(id(1), id(2));
