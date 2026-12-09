#include "util/json.h"

#include <doctest.h>

namespace json = cohear::json;

TEST_SUITE("cohear.json")
{
    TEST_CASE("objects, arrays, numbers, strings and literals parse")
    {
        const auto value = json::parse(R"( {"a": [1, -2.5e3, true, false, null], "b": {"c": "d"}} )");
        REQUIRE(value);
        const auto &a = value->find("a")->as_array();
        REQUIRE(a.size() == 5);
        CHECK(a[0].as_int() == 1);
        CHECK(a[1].as_number() == -2500.0);
        CHECK(a[2].as_bool());
        CHECK_FALSE(a[3].as_bool(true));
        CHECK(a[4].is_null());
        CHECK(value->find("b")->find("c")->as_string() == "d");
        CHECK(value->find("missing") == nullptr);
    }

    TEST_CASE("escapes decode to UTF-8, surrogate pairs to one code point")
    {
        const auto value = json::parse(R"("a\"\\\n▁😀")");
        REQUIRE(value);
        CHECK(value->as_string() == "a\"\\\n\xE2\x96\x81\xF0\x9F\x98\x80");
    }

    TEST_CASE("errors give where and why")
    {
        json::parse_error error;
        CHECK_FALSE(json::parse(R"({"a": [1, 2})", &error));
        CHECK(error.offset == 11);
        CHECK_FALSE(error.message.empty());
        CHECK_FALSE(json::parse("[1] x"));
        CHECK_FALSE(json::parse(""));
    }

    TEST_CASE("a value of another kind reads as the fallback")
    {
        const auto value = json::parse(R"({"n": "text"})");
        REQUIRE(value);
        CHECK(value->find("n")->as_number(7.0) == 7.0);
        CHECK(value->find("n")->as_array().empty());
    }

    TEST_CASE("the writer escapes strings and reads back as written")
    {
        cohear::json::writer w;
        w.begin_object()
            .string("text", "a \"quote\", a \\ and\n\x01")
            .string_or_null("none", "")
            .number("seconds", 1.25, 2)
            .integer("count", -3)
            .boolean("done", true)
            .begin_array("list")
            .integer({}, 1)
            .begin_object()
            .raw("inner", "[]")
            .end_object()
            .end_array()
            .end_object();
        CHECK(w.str() == R"({"text":"a \"quote\", a \\ and\n\u0001","none":null,"seconds":1.25,)"
                         R"("count":-3,"done":true,"list":[1,{"inner":[]}]})");
        const auto value = cohear::json::parse(w.str());
        REQUIRE(value);
        CHECK(value->find("text")->as_string() == "a \"quote\", a \\ and\n\x01");
        CHECK(value->find("list")->as_array().size() == 2);
    }
}
