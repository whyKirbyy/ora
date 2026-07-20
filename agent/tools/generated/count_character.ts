const [text, char] = process.argv.slice(2);
if (!text || !char) { console.error('Usage: count_character <text> <char>'); process.exit(1); }
const count = text.toLowerCase().split(char.toLowerCase()).length - 1;
console.log(count);