package ai.zenteiq.dhir.offline

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class TestTimeComputePlanTest {
    @Test fun simpleAutoIsOnePass() {
        assertEquals(1, TestTimeCompute.plan("नमस्ते", TestTimeCompute.Effort.AUTO, 128).passes)
    }

    @Test fun complexAutoGetsTwoPasses() {
        val p = TestTimeCompute.plan("कदम दर कदम गणना करें: 20 - 5 + 8, अंतिम उत्तर सत्यापित करें", TestTimeCompute.Effort.AUTO, 256)
        assertEquals(2, p.passes)
    }

    @Test fun deepIsBoundedToThreePasses() {
        assertEquals(3, TestTimeCompute.plan("simple", TestTimeCompute.Effort.DEEP, 128).passes)
    }

    @Test fun fastIsAlwaysOnePass() {
        assertEquals(1, TestTimeCompute.plan("तर्क और गणना 12 + 20", TestTimeCompute.Effort.FAST, 128).passes)
    }

    @Test fun mobileTokenCapIsEnforced() {
        try {
            TestTimeCompute.plan("question", TestTimeCompute.Effort.AUTO, 2048)
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("1..20,000"))
            return
        }
        throw AssertionError("Expected mobile token cap validation")
    }
}
